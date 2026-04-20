# Models

This folder holds locally loaded ONNX models. Nothing here is tracked in git.

## Text detection

Expected file: `ppocr_v4_det.onnx`

Run `scripts/download_model.sh` to fetch the default PaddleOCR PP-OCRv4
detection model (pre-converted to ONNX, ~4.7 MB). The DB-style output is a
per-pixel probability map; post-processing in `src/detector/postprocess.rs`
turns it into bounding boxes + polygon contours.

### Using a different model

Any DB-style text detector exported to ONNX works, as long as:

- Input:  `NCHW` float32, shape `[1, 3, H, W]`, RGB, normalized with
          PP-OCR mean `[0.485, 0.456, 0.406]` / std `[0.229, 0.224, 0.225]`.
- Output: a single probability map of shape `[1, 1, H, W]` (or `[1, H, W]`).

To swap models, drop the file here and pass `--model path/to/model.onnx` to
the server. CRAFT can be used after a light adapter — see
`postprocess.rs` for where to branch on output layout.
