# Security Policy

## Supported versions

Anspectra is in its first public release cycle. Security fixes are
applied to the latest released version only.

| Version | Supported |
| ------- | --------- |
| 1.5.x   | Yes       |
| < 1.5   | No (never published) |

## Reporting a vulnerability

Please do **not** open a public issue for a suspected vulnerability.
Use GitHub's private vulnerability reporting on this repository
(Security tab -> "Report a vulnerability"):
https://github.com/goutamnarayankar/Anspectra/security/advisories/new

Include a minimal reproduction, affected version, Python/NumPy
versions, and whether the native accelerator was active
(`anspectra.native_available()`).

## Scope notes

- Anspectra processes arrays and image files you give it; it makes no
  network calls and collects no telemetry.
- Model bridges load model files/objects **you** supply through the
  framework you installed (ONNX Runtime / LiteRT / TFLite / PyTorch).
  Only load model files from sources you trust — some framework
  formats can execute code during loading, which is outside
  Anspectra's control.
- `anspectra.read` / `anspectra.save` use Pillow; keep Pillow updated
  for image-parser fixes.
- The optional C accelerator validates buffer sizes against the
  declared dimensions and falls back to NumPy when unavailable.
