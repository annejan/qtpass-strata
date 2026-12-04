# QtPass strata

Watch the film: https://youtu.be/1SwmYHVMlYA (4K, 1:45)

All three films in one world: https://youtu.be/R2otmal-P-A (4K, 3:12, code in [qtpass-world](https://github.com/annejan/qtpass-world))

Twelve years of QtPass history as a canyon wall. Left to right is time:
3 m per calendar year plus 40 m spread over all commits, so busy months get
room. Each layer of rock is what was written in one month (git-of-theseus
cohorts, translations excluded). The code keeps the sandstone of its year,
the tests are green malachite on top of it, and the forms, build files and
docs are a tint in between.

A glowing front, "now", travels along the wall and lays the rock down.
Behind it every layer is as thick as that month's code that still survives
_now_, so the old walls wear down as 2026 rewrites them; a faint high-water
line shows where they once stood. Commits are sparks at the front, coloured
by author; releases are beacons, and their names stay raised in the rock;
the one CVE (CVE-2017-18021) is a red
fault that v1.2.1 seals; the languages are a river of light at the
foot of the wall, with a tributary wherever new ones joined. 2014–2015 by
day, the quiet years by night, and 2026 as an eruption. The film ends on a
side view where the canyon is the survival chart.

## Files

- `kinds.py`: the kinds of file (source, forms, build & CI, docs, tests) and
  one git-of-theseus run for each
- `prep.py`: cohorts, commits, locales and stats into `scene_data.json`
- `timeline.py`: the one clock (cursor, camera path, title times) shared by
  the scene, the cards and the sound
- `build_scene.py`: builds the scene in Blender and renders it, rebuilding
  the wall, plateau, end faces, sparks and river for every frame (numpy)
- `cards.py`: Lato title cards with the QtPass logo, as transparent PNGs
- `audio.py`: the soundtrack (wind, drone, commit pings, release booms,
  eruption), generated with numpy and scipy
- `finish.sh`: bloom, vignette, grain, fades, titles and sound into an MP4

## Pipeline

```sh
python3 -m venv .venv && .venv/bin/pip install git-of-theseus
python3 kinds.py ~/Projects/QtPass main           # -> data/kinds/*/cohorts.json
git -C ~/Projects/QtPass log --format=%ct refs/heads/main -- > data/commit_times.txt
git -C ~/Projects/QtPass log --use-mailmap --format='%ct%x09%aN' refs/heads/main -- \
  > data/commits.tsv
# data/locales.json: [["YYYY-MM-01", number of .ts files], ...] per month
python3 prep.py                                   # -> scene_data.json
blender -b --factory-startup -P build_scene.py -- --stills 40,850,1500,2450 --pct 25
blender -b --factory-startup -P build_scene.py -- --pct 100 --samples 64 --anim
python3 audio.py audio.wav
./finish.sh renders/frames qtpass-strata.mp4
```

2520 frames at 24 fps (105 s), 3840x1608 (2.39:1) at 100 %. `--anim` takes
`--start N --end M` to render part of the film. `--save scene.blend` writes
the scene at frame 1; the per-frame geometry is driven by the script, not by
the .blend.

## The films

Films about [QtPass](https://qtpass.org), each counted from its git history:

- [QtPass strata](https://github.com/annejan/qtpass-strata): the history as a
  canyon wall. Film: <https://youtu.be/1SwmYHVMlYA>
- [QtPass city](https://github.com/annejan/qtpass-city): the tests as a city
  at night. Film: <https://youtu.be/ubEiNRO2dns> (with Ukrainian titles:
  <https://youtu.be/_q3vvii42FE>)
- [QtPass orbits](https://github.com/annejan/qtpass-orbits): the classes as a
  solar system. Film: <https://youtu.be/g7piAI_qoxE>
- [QtPass, one world](https://github.com/annejan/qtpass-world): the three as
  one place, on one clock. Film: <https://youtu.be/R2otmal-P-A>
- QtPass 2.0, the party: everyone who made QtPass, as stars over that world.
  It is coming with QtPass 2.0, made in qtpass-world.

qtpass-world is becoming the home of all of them. The one-world film and the
party will render from one repo, on shared parts. After QtPass 2.0 the three
single films move in too, made again on the same engine.

## License

[REUSE](https://reuse.software) compliant; `REUSE.toml` says which file is
under which terms, the texts are in `LICENSES/`:

- the code and everything else of this film: MIT (see also `LICENSE`), so
  take it and make your own
- the Lato fonts in `assets/fonts/`: SIL Open Font License 1.1, by Łukasz
  Dziedzic
- the QtPass logo: CC0, after
  [Heart-padlock by AnonMoos](https://commons.wikimedia.org/wiki/File:Heart-padlock.svg),
  as in QtPass
- the data counted from QtPass's git history (`data/` and
  `scene_data.json`): GPL-3.0-or-later, as QtPass itself
