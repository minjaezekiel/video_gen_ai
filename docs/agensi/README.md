# Agensi listing assets

Everything here is generated from real tool output and real render frames.
Nothing is a mockup.

## Logo

Three concepts, same palette. Pick one and delete the other two.

| file | concept |
|---|---|
| `logo-a.*` | play triangle + voice waveform — most universally legible |
| `logo-b.*` | film frame + terminal prompt — says "film" *and* "command line" |
| `logo-c.*` | speech bubble + play — says "video that talks" |

Each ships as `.svg` (source, scales to any size) plus `256`, `512` and
`1024` px PNGs. `05-wordmark.png` is the horizontal lockup (currently built
on `logo-b`; edit the script to swap).

**Upload `logo-<x>.png` (512x512).** Its corners are transparent, so it sits
correctly on a light or a dark card. `logo-<x>-square.png` is the same mark
full-bleed with no rounding -- use that one instead if the platform applies
its own corner radius, otherwise the rounding doubles up and looks wrong.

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
