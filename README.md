# Image Classifier

Give it any photo and it tells you what's in it. It uses MobileNetV2, a model
that's already been trained on millions of images across 1000 categories, so I
don't have to train anything — this is transfer learning. It prints the top 3
guesses with confidence.

## run

```bash
pip install tensorflow pillow numpy
python classify.py cat.jpg
```

example:

```
Egyptian_cat        71.2%
tabby               18.9%
tiger_cat            6.4%
```

(first run downloads the model weights, ~14MB)

tags: python, ai, ml, deep-learning, tensorflow, transfer-learning

mind blown that you can classify almost any object in like 10 lines of code.
