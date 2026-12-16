# ComfyUI Local Scene Director

Local LLM helper nodes for ComfyUI multi-scene video workflows (built around MiniMax H3 reference-to-video, but the nodes are generic).

All LLM nodes talk to an **OpenAI-compatible local server** through its `/v1/chat/completions` endpoint. Any such server works, for example **llama.cpp** (`llama-server`), **LM Studio** or **Ollama**. Nothing is sent to an online service, and the pack has no third-party Python dependencies (standard library only).

## What it does

- **Scene JSON** reads one JSON box that sets the prompt, the length (seconds) and the number of scenes of a multi-scene workflow. If the box is empty, the manual scene values pass through unchanged. `@image1`, `@video1` and `@audio1` style tags are converted to `<Picture 1>`, `<Video 1>` and `<Audio 1>`.
- **Local Scene Director (LLM)** is optional. From a short brief (characters, place, mood, total seconds, number of scenes) a local LLM writes a detailed scene JSON in the same format. Locked phrases, such as reference tags, are kept verbatim in every scene. Dialogue is only kept when the brief explicitly asks for speech; otherwise every scene ends with a "No dialogue" line.
- **Local Prompt Enhancer (LLM)** expands a short idea into one polished English prompt for MiniMax video, Kling video, Ideogram stills or a generic target. Locked phrases are guaranteed to appear verbatim. Body/proportion words are discouraged so the LLM does not change a character's proportions. With `enabled = false` the prompt passes through unchanged.
- **Local Slot Prompt (LLM)** fills `{SLOT}` placeholders in a prompt template with a local LLM while keeping the template text verbatim. Slots can be fixed with `SLOT=value` overrides.

## Nodes

| Node (class) | Display name | Purpose |
|---|---|---|
| `LocalSceneDirector` | Local Scene Director (LLM) | Writes a multi-scene JSON from a short brief with a local LLM |
| `SceneJSON` | Scene JSON | Scene JSON box: prompts, seconds and scene count |
| `LocalPromptEnhancer` | Local Prompt Enhancer (LLM) | Expands a short idea into one polished English prompt |
| `LocalSlotPrompt` | Local Slot Prompt (LLM) | Fills `{SLOT}` placeholders in a template |

All nodes are in the category **AI Atelier/Scene**.

### LLM settings

- `llm_url`: base URL of the OpenAI-compatible server, default `http://127.0.0.1:8080/v1`. Change the port to match your server:
  - llama.cpp `llama-server`: often `http://127.0.0.1:8080/v1`
  - LM Studio: usually `http://127.0.0.1:1234/v1`
  - Ollama: `http://127.0.0.1:11434/v1`
- `llm_model`: model name sent to the server, default `local-model`. llama.cpp ignores it. For LM Studio or Ollama, enter the name of the loaded model.
- The server must already be running; the nodes do not start it. Timeout is 180 s per node.

## Installation

**ComfyUI-Manager:** open Manager, choose *Install via Git URL* (or search for "Local Scene Director" once it is listed) and paste the repository URL, then restart ComfyUI.

**Manual (git clone):**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/studio-ai-atelier/ComfyUI-LocalSceneDirector
```

Then restart ComfyUI.

## Example workflow

- [`example_workflows/minimax_h3_multiscene_allinone.json`](example_workflows/minimax_h3_multiscene_allinone.json): MiniMax H3 reference-to-video, 1 to 5 connected scenes joined into one MP4, with the Scene JSON controller, the optional LLM director and per-scene prompt enhancers.
- Video / walkthrough: _link coming soon_

The example workflow also uses these public node packs: KJNodes, ComfyUI-CodecOPSD and Minimax-H3-Temporal-Latent-Upscaler (only for the optional de-smear pass). Its reference files (`reference_1.png`, `reference_2.png`, `reference_3.png`, `reference_video.mp4`) are placeholders; replace them with your own.

## License

MIT. See [LICENSE](LICENSE).
