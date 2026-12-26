# Image to text

Adds `see_image`, a tool that describes a PNG/JPEG/WebP/GIF image with a vision model and returns text. For the configured text-only providers it also replaces image blocks in user messages and tool results with a text placeholder carrying the normalized image path, so the text-only model never receives image input. It hides `read_image` from those agents, leaving `see_image` as the image tool.

## Configuration

- `visionProvider` — provider id of the vision model (default `apinet`).
- `visionModel` — model id (default `deepseek-v4.1-flash-abliterated`).
- `textOnlyProviders` — provider ids whose images are replaced with text (default `compute-cheap`).
- `maxTokens` — output token limit for the vision call (default `8192`).
- `reasoningEffort` — reasoning effort for the vision call (default `low`).

## Usage

The model calls `see_image` with the image path and an optional question. For a text-only route, attach an image as usual: the model sees a placeholder with a normalized copy path and calls `see_image` on it.
