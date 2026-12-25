# Tools

These scripts make the track textures of the game 2 or 4 times as large and keep repeating textures free of visible seams. You can use them for your own pack too.

## Run it

You need Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). From the root of this repository, run:

```sh
cd Tools
uv run build.py --mods mhk2 --mod mhk2=/path/to/Mods/mhk2 --only 'mhk2/Tracks/mhk2_egypt/*'
```

| Option | Meaning |
| --- | --- |
| `--mods` | The ids of the mods to work on. Without it, the script takes all of the game's mods. |
| `--mod` | Where the mod is on your computer. Use an installed mod or an unpacked release. |
| `--only` | Limits the run to matching textures |

The upscaling model is downloaded on the first run. The results are in the `Assets` folder of the repository. Copy them into the `Assets` folder of your own pack. Textures that haven't changed are skipped.

## What happens to a texture

1. `uvs.py` reads from the mod in which directions the tracks repeat the texture.
2. `seamless.py` repairs a visible seam at the repeated edges. The names in `keep-seams.txt` are left alone.
3. `upscale.py` enlarges the picture with the model [4xNomos8kSC](https://github.com/Phhofm/models/releases/tag/4xNomos8kSC) and keeps the original colours.
4. The result is saved as JPG, or as PNG if it has transparent parts. `manifest.json` records how each texture was made.

Textures larger than 512 pixels or smaller than 96 pixels are left out.

## Use your own picture for a texture

Put it at `Tools/generated/` followed by the path of the texture, for example `Tools/generated/mhk2/Tracks/mhk2_egypt/Textures/sandroad.png`. The script then uses your picture and matches its colours to the original. This doesn't work for textures with transparent parts.

## Repair a seam

`seamless.py` also works on a single picture:

```sh
uv run seamless.py in.png out.png --axes uv --size 1024 --preview tiled.png
```

`--axes` says in which directions the picture repeats. `u` is horizontal and `v` is vertical. With `--method heal`, the picture keeps its size and only the seam changes.
