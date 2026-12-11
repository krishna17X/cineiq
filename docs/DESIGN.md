# CineIQ dashboard: design direction

**Thesis.** A repertory cinema's programme sheet: every film on your bill comes with a curator's note explaining why it is there.

**Feels:** archival, warm, precise. **Must not feel:** like a Netflix clone (no red/black glow).

**Reference system.** 1970s film-festival catalogues and the projection booth: warm charcoal house lights down, cream programme paper, one tungsten-amber bulb.

**Rejected defaults.** Netflix red; emoji section headers; Streamlit's stock metric-card row; gradient hero.

**Signature element.** The ticket-stub recommendation card: perforated edge, amber reel number, and a thin film-strip bar whose segments are the ranker's SHAP contributions by reason group.

## Tokens
| Role | Value |
|---|---|
| `--house` (page) | `#15120f` |
| `--stage` (raised surface) | `#1f1a15` |
| `--stage-2` (hover / inset) | `#29231c` |
| `--rule` (hairlines) | `#3b3229` |
| `--ink` (text) | `#efe6d6` |
| `--ink-muted` | `#b3a590` |
| `--ink-faint` | `#857865` |
| `--tungsten` (single accent) | `#e8a33d` |
| `--reel-red` (negative contributions only) | `#c8553d` |

Type: Fraunces (titles, programme voice) + IBM Plex Sans (body, data, tabular numbers). Scale 1.25. Radius 6 px base. Depth by lightness steps only, no drop shadows. Motion: 160 ms ease-out on hover lift, none elsewhere.

Reason-group colours (film strip and charts): Similar viewers `#e8a33d`, Genre `#d9c7a3`, Director `#8fae8b`, Cast `#7f9cb3`, Acclaim `#c9a0dc`, Audience sentiment `#e07a5f`, Trending `#f2cc8f`, Popularity `#9c8f7d`, Era `#6d8a96`.
