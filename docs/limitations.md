
# Limitations

- Native propagation stages numbered JPEGs for Meta's frame loader and original decoded PNGs for overlays. It loads the SAM video tensor into system memory at roughly 12 MiB per frame, plus model state. Use short clips on a 16 GB machine.
- Appearance descriptors depend on clothing, pose, illumination, the training domain, and crop quality. Fixed references can miss a returning target or accept a similar-looking candidate.
- MP4 output is silent and uses OpenCV's MP4V codec. Metadata-based timing assumes constant frame rate. Some codecs report inaccurate frame counts, and partial decode detection depends on the reported count.
- Large model files and input videos are external to the repository. CPU inference may be slow, while CUDA availability and memory depend on the installed PyTorch build and hardware.
