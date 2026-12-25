# VizWiz Image Captioning — ViT + Transformer

Modular project scaffold: pretrained ViT-B/16 visual encoder, autoregressive Transformer decoder, training/validation loop, best-checkpoint selection, early stopping, mixed precision, evaluation, Streamlit demo, and three decoding strategies (greedy, beam search, nucleus sampling).

## Dataset configuration (mandatory)
Open `src/config.py` and set:
```python
IMAGE_DIR = Path(r"E:\your_extracted_dataset\images")
ANNOTATION_FILE = Path(r"E:\your_extracted_dataset\train.json")
```
The parser supports common JSON records with `image`/`filename` and `caption`/`captions`, COCO-style `images`+`annotations`, JSONL, CSV, and image<TAB>caption files. Dataset mirrors vary. Run inspection and validation before training.

**Important:** VizWiz releases may contain questions/answers or image-quality metadata rather than image-caption references. This model needs actual human-written image descriptions. Verify your annotation file contains captions; do not treat questions or answers as captions.

## Existing shared environment (Windows CMD)
```cmd
E:\Python_Environments\ImageCaptioning\Scripts\activate.bat
cd /d E:\VizWiz_ViT_Transformer_ImageCaptioning
python -c "import torch,torchvision; print(torch.__version__,torchvision.__version__,torch.cuda.is_available())"
pip install -r requirements.txt
```
Keep your working CUDA-enabled PyTorch/Torchvision installation; do not reinstall it unnecessarily. The first model run may download pretrained ViT weights. Set `TORCH_HOME` to your E: cache before launching Python if required.

## Validate first
```cmd
python -m scripts.inspect_annotations
python -m scripts.check_dataset
```
Confirm image matches are plausible and sample text is genuine image description. Do not train if match count is zero or annotation format is wrong.

## Train
```cmd
python -m src.train
```
Image-level deterministic split: 80% train, 10% validation, 10% test. Captions for an image stay within its split to avoid image leakage. Best checkpoint is selected by validation loss:
`artifacts\checkpoints\best_model.pth`

## Inference
```cmd
python -m src.inference --image "E:\path\sample.jpg" --strategy beam
```
Choices: `greedy`, `beam`, `nucleus`.

## Evaluate
```cmd
python -m src.evaluate
```
Uses all parsed reference captions available for each held-out test image and reports BLEU-1..4. For benchmark reporting, follow the official split/evaluation protocol if your VizWiz caption dataset provides one. Random split scores are project baseline scores, not official benchmark scores.

## Streamlit
```cmd
streamlit run app.py
```

## RTX 3050 Laptop 4GB starting settings
`BATCH_SIZE=2`, `FREEZE_VIT=True`, `NUM_WORKERS=0`, AMP enabled. If CUDA OOM occurs, reduce batch size to 1. The ViT backbone is frozen by default to reduce training memory. Adjust settings only after a successful baseline run.

## Engineering scope
This is a reproducible academic/research baseline with modular code and practical training controls. It is not a production deployment or a claim of state-of-the-art performance. Verify data schema, licensing, official split, references, and metrics before publishing results.
