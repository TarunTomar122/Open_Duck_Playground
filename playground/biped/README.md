# Ted (Gooseby) walking task

This folder trains the walking policy for [Ted (Gooseby)](https://github.com/TarunTomar122/ted-gooseby), a small 10-servo biped. It started from `open_duck_mini_v2/joystick.py` in this repo (commit b9be205). Thanks to Antoine Pirrone for Open Duck Mini and this playground.

Clone this branch into `train/Open_Duck_Playground` inside the ted-gooseby repo, because it reads the robot model and gait tables from `../../sim/`. The setup, the training command for the best policy and the results are in [ted-gooseby/docs/sim-and-training.md](https://github.com/TarunTomar122/ted-gooseby/blob/main/docs/sim-and-training.md).

| File | What it does |
|---|---|
| `joystick.py` | The task: follow a joystick command (forward speed, turn rate) while loosely imitating the gait table. Fixes several Open Duck randomisation bugs. |
| `randomize.py` | Domain randomisation: friction, masses, servo strength and friction. |
| `reference.py` | Looks up the reference step from Ted's gait table. |
| `runner.py` | Trains with Brax PPO. `--smoke` runs a quick CPU test. |
| `render_progress.py` | Renders snapshots driving a fixed route, side by side. |
| `constants.py` | Paths to the model and gait tables. |
