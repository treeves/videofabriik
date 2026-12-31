# Update from the Forest: show config

`show.yaml` here is a copy of the live file at `$VF_HOME/shows/update-from-the-forest/show.yaml`
(default `~/videofabriik-jobs`). The `kit/` it points at (intro, logo, music, sound effects) is
Arbory Digital's licensed media and stays out of git; on a new box, copy it from OneDrive
`_video/INTRO ASSETS/` (see docs/EPISODES.md) or rsync it from a box that has it:

    rsync -a ~/videofabriik-jobs/shows/update-from-the-forest/ baymax:videofabriik-jobs/shows/update-from-the-forest/

`examples.yaml` (past titles, descriptions and chapters, for the AI's voice) is rebuilt with:

    uv run vf show examples update-from-the-forest --playlist "https://www.youtube.com/playlist?list=PLFx9Cm5m8RhTE-wIeGNw9R1BJof7ZV7r1"
