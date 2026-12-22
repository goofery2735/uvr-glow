# uvr-glow

uvr-glow is a graphical rewrite of [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) by Anjok07, and a lot of its code comes from there. Models run through [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator). What uvr-glow adds is a new interface, speed improvements, Triton built in, and support for HyperACE BS-Roformer models.

## Credits

- Ultimate Vocal Remover by Anjok07 and contributors, python-audio-separator by Andrew Beveridge, and BS-RoFormer by Phil Wang are all MIT licensed. Their notices are in `THIRD_PARTY_NOTICES.md`.
- The HyperACE network code is by pcunwa. It has no published licence, so it isn't in this repo. SETUP downloads it from [the creator's page](https://huggingface.co/pcunwa/BS-Roformer-HyperACE).
- Models belong to their creators. Check each one's terms before using it commercially.

## Install

[**Download uvr-glow.zip**](https://github.com/goofery2735/uvr-glow/releases/latest/download/uvr-glow.zip), unzip it, then double-click **SETUP.bat**. It installs anything that's missing (it may ask for admin once), adds the shortcuts and starts the app. Running it again is safe, because it skips whatever is already done.

You'll need an NVIDIA graphics card. SETUP installs Python 3.10, PyTorch with CUDA and the other packages, which comes to a few GB, so give it time. It then adds a **uvrglow** shortcut to the desktop.

## Using it

Drop a song on the window, pick a sound, press **Separate**.

- **Blend** averages two instrumental models, HyperACE v2 and Leap Xe. It needs both of them in the `models` folder. It scored highest of the versions compared against the official instrumentals of six songs.
- **One model** uses only the model you pick.
- **Deep clean** mixes several models and cleans up leftover vocals. It's the slowest.

**De-limiter** is an extra step before any of the three. It undoes the squashing from loud mastering, so drums get their punch back. The result can come out a little quieter. It needs the De-limiter model from the table below.

Everything else (output folder, file type, glue, overlap, speed) is behind the gear.

## Models

Models aren't included. Download the ones you want from their creators and put each `.ckpt` file and its matching `.yaml` in the `models` folder. These are the recommended ones:

| Model | Files | Creator |
|---|---|---|
| MelBand Roformer Instrumental | `inst_gabox.ckpt`, `inst_gabox.yaml` | Gabox, https://huggingface.co/GaboxR67 |
| MelBand Roformer Flowers v10 | `inst_gaboxFlowersV10.ckpt`, `.yaml` | Gabox |
| MelBand Roformer Karaoke v2 | `Karaoke_GaboxV2.ckpt`, `karaokegabox.yaml` | Gabox |
| MelBand Roformer Deux | `becruily_deux.ckpt`, `config_deux_becruily.yaml` | Becruily, https://huggingface.co/becruily |
| BS Roformer HyperACE v2, instrumental and vocals | `bs_roformer_inst_hyperacev2.ckpt`, `bs_roformer_voc_hyperacev2.ckpt`, plus their `.yaml` | see pcunwa, https://huggingface.co/pcunwa |
| MelBand Roformer Fullness | `Fullness.ckpt`, `Fullness.yaml` | see pcunwa or Gabox |
| BS Roformer Leap Xe, instrumental | `bs_leap_xe_inst.ckpt`, `leap_xe_config_inst.yaml` | pcunwa, [in the Xe folder](https://huggingface.co/pcunwa/BS-Roformer-Leap/tree/main/Xe) |
| BS Roformer De-limiter | `becruily_delimit.ckpt`, `config_becruily_delimit.yaml` | Becruily, https://huggingface.co/becruily/bs-roformer-delimit (non-commercial licence, CC BY-NC 4.0) |
| Demucs v4 (htdemucs) | downloaded automatically when needed | Meta |

The models above show up by their proper names (from `known_models.json`). Any other model works too: put `name.ckpt` and `name.yaml` side by side in `models` and it appears in the list as `name`. If its config has a different name, add the pair to `models/download_checks.json` under `roformer_download_list`, in the same layout as `known_models.json`.
