# Agensi listing assets

Everything here is generated from real tool output and real render frames.
Nothing is a mockup.

## Logo

The mark is a film frame holding a terminal prompt: it says *film* and
*command line* at once, which is what the tool is. It stays readable down to
32 px.

| file | use |
|---|---|
| `logo-b.png` | **upload this** — 512x512, transparent corners, sits on a light or dark card |
| `logo-b-square.png` | same mark full-bleed, no rounding — use if the platform rounds icons itself, or the radius doubles up |
| `logo-b-256.png`, `logo-b-1024.png` | other sizes |
| `logo-b.svg`, `logo-b-square.svg` | source, scales to anything |
| `05-wordmark.png` | horizontal lockup, 2400x600 — for a README or page header, **not** the screenshot gallery |

Concepts A (play + waveform) and C (speech bubble + play) were dropped. They
are in the history if they are ever wanted: `git log --diff-filter=D -- docs/agensi`.

## Agensi requirements

| requirement | what to upload | status |
|---|---|---|
| Logo: square, 512x512, max 5 MB | `logo-b.png` | 512x512, 0.04 MB |
| Screenshots: up to 6, max 10 MB each | `01`-`04` below, in order | 4 images, largest 1.7 MB |
| Cover (first screenshot) | `01-hero.png` | 3200x1800, 16:9 |
| Demo video: MP4/WebM, max 50 MB | `../the-boy-and-the-cat.mp4` | MP4, 8.5 MB, 32 s |

`05-wordmark.png` is **not** a screenshot -- it is for a header or README, not
the gallery. That leaves two of the six screenshot slots free.

## Screenshots

| file | what it shows |
|---|---|
| `01-hero.png` | 1600x900 banner: the pitch plus four frames from the Wan render |
| `02-capability-report.png` | `--doctor` — the machine probe, and that it runs offline |
| `03-render-session.png` | a real render: scene list, shot list, progress, cast |
| `04-screenplay-on-disk.png` | the screenplay the tool writes, as editable markdown |

The hero frames come from `docs/the-boy-and-the-cat.mp4`, generated offline on
an integrated GPU. The terminal captures are literal stdout, recoloured for
legibility only — no wording was changed.

**Note:** `02-capability-report.png` was taken on the Intel Mac, where the
diffusion and Wan backends correctly report themselves unavailable. That is an
honest picture of graceful degradation, but if you would rather show a machine
with Wan installed, retake it on the Windows box with the same command.
