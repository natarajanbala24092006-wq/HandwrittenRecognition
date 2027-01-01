# Handwritten Character Recognition (CodeAlpha Task 3)

A Convolutional Neural Network that recognises handwritten digits (0-9).

**Dataset:** MNIST, 60,000 training and 10,000 test images (downloaded on first run).

**Model:** 2 convolution + max-pooling blocks, dropout, dense layer, softmax output. 8 epochs, Adam.

**Test accuracy:** 99.18% (may vary slightly between machines).

**Run:** `pip install -r requirements.txt` then `python handwritten_recognition.py`

![Sample predictions](sample_predictions.png)
![Confusion matrix](confusion_matrix.png)

**Scope:** digits only. It can be extended to letters with EMNIST.
