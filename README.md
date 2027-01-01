# ORBIT v0

ORBIT plans a pre-contact approach for a seven-joint manipulator on a free-floating spacecraft. Before committing to a trajectory it checks whether the arm can return to its home posture after an interruption, subject to a retreat deadline, geometry, actuator limits and a nominal 10% reaction-wheel momentum reserve.

## Download the research data

**[Download the complete PAPER results (.zip, 11.98 MB)](https://drive.google.com/uc?export=download&id=1l6cm9V0IH0twhrM6meMRyzq3-UhiZDe7)** · [View the same archive on Google Drive](https://drive.google.com/file/d/1l6cm9V0IH0twhrM6meMRyzq3-UhiZDe7/view?usp=sharing)

The archive contains all 240 case checkpoints, 2,160 policy records, the model XML, summary tables, figures, six simulation views and selected full-rate traces. No simulation is needed to inspect it.

- File `ORBIT_v0_PAPER_32fac8839781ef_complete.zip`
- SHA-256 `30c6ce1c2cfb38c7aa2f94141232fbb940ef85340f6600bbc00aaf53beca453c`
- Experiment signature `32fac8839781ef`. Wall-clock measurements and archive hashes can vary across runs.

## Run the experiment

Use an Internet-connected Linux x86-64 CPU with Python 3.12 or 3.13 and pip. The launcher installs pinned wheels in an isolated temporary environment. Offscreen rendering uses EGL. GCC accelerates trajectory screening when available.

```bash
git clone https://github.com/vitor-souza-ime/orbit.git
cd orbit
python3 main.py
```

For Colab, paste the full contents of [main.py](main.py) into a single code cell and allow the Drive mount. In Kaggle, enable Internet and preserve the working directory across sessions. For a short installation test, change the first line to `MODE = "SMOKE"`. Restore `MODE = "PAPER"` for the evaluation.

| Mode | Seeds per scenario | Matched cases | Purpose |
| --- | --- | ---: | --- |
| SMOKE | 0 | 8 | Basic check, including one expected ORBIT refusal |
| PILOT | 0–2 | 24 | Small trial that includes SMOKE |
| DEVELOPMENT | 1000–1029 | 240 | Development and tuning |
| PAPER | 4101–4130 | 240 | Evaluation on disjoint seeds |

The default output folder is `ORBIT_v0_results` in the working directory, MyDrive on Colab or /kaggle/working on Kaggle. Rerun unchanged in the same location to resume. Keep the individual checkpoint folders. Do not run concurrent writers in one folder. Set `MAX_MINUTES` to pause between cases, or leave it at zero to finish. `ALL_TRACES = False` keeps the metrics for every case and full-rate arrays for selected cases. Switching it on creates a separate run.

## Reading the PAPER results

- Start with `manifest.json` and `summary.csv`. A complete run has 240 matched cases and nine policies. Refusals count as zero. Identical trajectories may be shared across methods.
- In `episodes.csv`, `both` requires successful uninterrupted and interrupted branches. A `protected` case also retains at least 10% wheel momentum reserve throughout both simulated branches. The prefixes `f_` and `a_` identify the two branches.
- `paired_differences.csv` uses 4,000 paired bootstrap draws stratified by scenario and deadline. `common_cases.csv` reports subgroups defined by ORBIT acceptance. `timing.csv` separates approach planning from branch selection.
- `retreat_grid.csv`, `midpoints.csv`, `midpoint_summary.csv` and `selection.csv` describe candidate screening and the post-selection check. `frame_index.csv` links the simulation views to recorded states.

| Policy | Accepted | Both successful | Protected |
| --- | ---: | ---: | ---: |
| Fast-fixed | 240 | 231 | 186 |
| Reactive | 240 | 239 | 195 |
| Min-torque | 240 | 238 | 207 |
| Forward-reserve | 226 | 226 | 208 |
| Ruckig | 240 | 184 | 149 |
| Grid-0 | 216 | 216 | 189 |
| Grid-10 | 198 | 198 | 198 |
| Retimed | 200 | 200 | 200 |
| ORBIT | 224 | 224 | 221 |

## Scope and limitations

The target follows prescribed motion. The benchmark ends before contact and uses simplified clearance geometry. Three combined-disturbance cases (S8 seeds 4102, 4105 and 4109) fell below 10% realized reserve. One interrupted S7 run (4104) showed torque clipping. The extra nominal audit passed 4,479 of 4,480 checks and found no feasible tested return at 67.5% progress for S5 seed 4107. Sampling cannot establish continuous-time safety.

The Ruckig policy is a configured joint-space return generator. It encountered torque clipping in every interrupted case. The Basilisk MJScene replay checks a selected torque history using the MuJoCo engine. These experiments provide simulation evidence only. Hardware validation remains future work.
