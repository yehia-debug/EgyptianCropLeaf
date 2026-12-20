---
title: Egyptian Crop Leaf Disease Classifier
sdk: gradio
app_file: src/app.py
---

# Egyptian Crop Leaf-Disease Classifier

A university capstone that diagnoses tomato leaf diseases from a photo (10 classes, including healthy)
and compares two methods on the same test images: a classical colour/texture + kNN baseline and a
transfer-learned MobileNetV2. It runs on your own computer. It is a study tool, not farming advice.

| Test | kNN | CNN |
|---|---|---|
| Accuracy, 2,736 PlantVillage test photos | 92.8% | 92.0% |
| Accuracy, 15 real web photos | 6.7% | 26.7% |

## Demo

![The web app diagnosing a leaf photo, then the model comparison table](docs/demo.gif)

The demo leaf photo is public domain (CC0), from Wikimedia Commons.

## Quick start

1. Install [Python 3.12 or newer](https://www.python.org/downloads/).
   On Windows, tick **Add python.exe to PATH** in the installer.
2. On this GitHub page, click **Code** > **Download ZIP**, then unzip it.
3. Start it:
   - **Windows:** double-click `run.bat`.
     If Windows shows "Windows protected your PC", click **More info** > **Run anyway**.
   - **Mac / Linux:** run `sh run.sh` in a terminal in this folder.
4. Open http://localhost:7860 and drop a tomato leaf photo into the box.

The first start downloads the requirements and takes a few minutes. The trained models are included.

## Limitations and challenges

**Limitations**
- We wanted it to work on everyday photos. The models learned from clean dataset photos, and on 15 web
  photos the CNN got 4 right and kNN got 1. Not solved: do not rely on answers for real photos.
- We planned to cover crops such as date palm too. We only had tomato data. Not solved: any other picture
  still gets a tomato label.
- We wanted a solid real-photo test. We found no suitable photos for 3 of the 10 classes, and the labels were
  not checked by a plant expert. Not solved: treat the real-photo scores as rough.

## Training it again (optional)

Put photos in `data/raw/<class_name>/`, then:

```bash
python -m src.cli --train-classical
python -m src.cli --train-cnn --epochs 10   # downloads ImageNet weights once
python -m src.cli --compare                 # report and chart in data/output
python -m src.cli --predict leaf.jpg
python -m src.cli --watch                   # results for photos dropped into data/inbox/
pytest && ruff check .
```

Splits are stratified (70/15/15, seed 42) and the same for both models. With PlantVillage's
`data/leaf-map.json` (not included), all photos of one leaf stay in the same split.

## License

[MIT](LICENSE) for the code. The PlantVillage images used for training are not included.
