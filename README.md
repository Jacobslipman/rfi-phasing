# Rfi-phasing
Recovering faint Starlink Radio Frequency Interference (RFI) in Murchison Widefield Array (MWA) data using satellite-phased visibilities.

RFI signatures from Starlink generation 2 satellites are often too faint to be visible in standard waterfalls, even after averaging and sky-subtraction (SSINS), though they may still appear in image space. Such emissions can escape waterfall-based flagging.

# Method

For each Starlink satellite that crosses an observation: 
1. Time Differencing (Optional): subtracts the mean of visibilities d steps before and after each timestep to subtract background sky (--d set to 0 to disable)
1. Phasing: Using each satellite’s RA/DEC track, identified by NORAD ID, the visibilities are phased to the satellite’s predicted sky position such that its emission adds coherently while the background sky averages down.
2. Baseline Selection: Due to the satellite’s motion throughout each integration, its emission is smeared into a streak, leading to a sinc-pattern in the uv-plane. At each integration for which the satellite is present in the observation, the uv-plane sinc pattern is modelled and only baselines predicted to retain a given percentage of the satellite’s emission are kept (--cutoff).
3. The selected visibilities are averaged over baselines and saved as waterfall plots for XX, YY, and XX+YY polarizations.

# Usage

```bash
python wf-phased.py /path/to/<OBSID>_calib_subtracted.ms [options]
```

| Option | Default | Description |
|---|---|---|
| `--outdir` | `plots/<OBSID>` | Output directory for plots |
| `--d` | `4` | Differencing offset in timesteps (`0` = no differencing) |
| `--cutoff` | `sinc(1/3)` | Keep baselines whose predicted signal fraction is at least this value |
| `--cat` | `V2M V2MO` | Satellite catalog(s) to search |
| `--norad` | all | Only run these NORAD ID(s) |

Plots are saved as `wf_<pol>_<catalog>_NORAD<id>_k<start>-<end>_OBSID<obsid>.png`.
