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
