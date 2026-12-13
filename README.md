# Boundary Defense

Boundary-aware patch localization with dynamic block spacing. Training uses one learned clean reference and four losses: boundary-to-reference repulsion, complete-patch-to-reference margin, clean-to-reference attraction, and RGB reconstruction. The reconstruction term adds background MSE and patch-region L1 against the paired clean image.

## Run

Install with Python 3.10 or newer. Use matching PyTorch and torchvision builds for your CPU or CUDA environment.

```sh
python -m pip install .
```

Place clean images in `data/clean/images/train2017/` and `data/clean/images/val2017/`. Put the corresponding `instances_train2017.json` and `instances_val2017.json` files in `data/clean/annotations/`. Only the COCO `images` list and its `file_name` values are needed. Put RGB or RGBA texture images in `data/patches/`. Training composites a texture onto each clean image and derives block labels from the compositing mask.

```sh
python -m boundary_defense.train \
  --clean-coco-root data/clean --patch-dir data/patches --output runs/train

python -m boundary_defense.localization \
  --weights runs/train/weights/best.pt --input example.png --output runs/prediction

python -m boundary_defense.verify runs/train
```

Training selects `best.pt` by the lowest validation loss. For a short CPU run, add `--device cpu --epochs 1 --train-limit 4 --val-limit 2 --workers 0` to the training command. Localization runs at the input resolution with 16×16 blocks by default. It chooses the spacing per image and saves `mask.png`, heatmaps, block scores, and the selected offset under `runs/prediction/example.png/`. Use a new output directory for each run.

Run the tests with `python -m unittest discover -s tests -v`.

## MIT License

Copyright (c) 2026 Boundary Defense contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
