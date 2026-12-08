
# Architecture

`src.main` streams OpenCV frames through the common initialization and an experiment runner. The detector and segmenter modules adapt the external models. The features module applies Torchvision preprocessing and L2 normalization. The tracker receives candidate embeddings and returns state and score observations. The native module instead drives the SAM 2.1 video predictor using the confirmed first-frame mask. Both runners share CSV, video, and plot output. The evaluator consumes per-frame annotations and recorded outputs independently of model inference.
