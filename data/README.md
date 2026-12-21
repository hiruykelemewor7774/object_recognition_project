# Data folder

By default you do not need to put anything here: `python main.py` downloads CIFAR-10
automatically through Keras (about 170 MB, first run only) and keeps it in `~/.keras/datasets/`.

## Optional offline copy (if the automatic download is blocked)
Create this folder structure and copy at least 1500 training and 500 test images per class into it:

    data/cifar10_images/train/airplane/*.jpg   (or .png)
    data/cifar10_images/train/automobile/*.jpg
    data/cifar10_images/train/bird/*.jpg
    data/cifar10_images/test/airplane/*.jpg
    data/cifar10_images/test/automobile/*.jpg
    data/cifar10_images/test/bird/*.jpg

A copy in exactly this layout is the GitHub repository `YoongiKim/CIFAR-10-images`
(download the ZIP, unzip, and move its `train` and `test` folders to `data/cifar10_images/`).
If this folder exists, the program uses it automatically (`--source auto`).
Force one source with `python main.py --source keras` or `python main.py --source folder`.