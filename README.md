# OCR Extract Feature CAD

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.9-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.9" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/YOLOv10-00FFFF?style=flat-square" alt="YOLOv10" />
  <img src="https://img.shields.io/badge/PaddleOCR-PP--OCRv4-2932E1?style=flat-square" alt="PaddleOCR" />
  <img src="https://img.shields.io/badge/PARSeq-Text_Recognition-6E40C9?style=flat-square" alt="PARSeq" />
  <img src="https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker" />
</p>

An end-to-end computer vision and OCR pipeline for extracting technical features, part codes, and structured specifications from engineering CAD drawings, served via both a **FastAPI** REST endpoint and a **batch CLI**, and exported directly to Excel (`.xlsx`).

---

![CAD OCR Feature Extraction](assets/teaser-cad-ocr.jpg)

---

## Pipeline Architecture

```mermaid
flowchart LR
  A["CAD Drawing Image (.png / .jpg)"] --> B["Super-Resolution Upscaling (GFPGAN / Real-ESRGAN)"]
  B --> C["Drawing & Core Region Detection (YOLOv10: best_draw.pt / v10x_1280.pt)"]
  C --> D["Text Detection & OCR (PaddleOCR PP-OCRv4 / PARSeq / Azure OCR)"]
  D --> E["Dictionary Similarity Matching (weight/dict.pkl)"]
  E --> F["Structured Excel Export (.xlsx)"]
```

---

## Key Features

- **Image Enhancement**: Upscales low-resolution CAD scans using `GFPGAN` and `RealESRGANer` before feature extraction.
- **Region & Core Localization**: Detects drawing boundaries and core feature regions with custom-trained **YOLOv10** weights (`best_draw.pt`, `v10x_1280.pt`).
- **Multi-Engine OCR**: Combines **PaddleOCR (PP-OCRv4)**, **PARSeq** (`parseq/`), and Azure Computer Vision / Document Intelligence utilities (`src/utils_azure.py`).
- **Dictionary Matching & Export**: Normalizes extracted labels against a reference dictionary (`weight/dict.pkl`) and exports structured reports to Excel via `openpyxl`.
- **API & Batch CLI**: Includes a FastAPI service (`main.py` / `api_core/ocr_api.py`) with Docker support (`Dockerfile`, `docker-shiba-ai/docker-compose.yml`) as well as batch local processing (`cli_ocr.py`).

---

## Repository Structure

```text
OCR_Extract-Feature-CAD/
├── api_core/                  # FastAPI processing pipeline (ocr_api.py, model.py)
├── src/
│   ├── cad_ocr/               # Core CAD OCR pipeline modules (e.g., ocr_3.py)
│   ├── canny.py               # Edge preprocessing utilities
│   ├── cor_similar.py         # Similarity matching utilities
│   ├── utils.py               # Image and YOLO loading helpers
│   ├── utils_azure.py         # Azure OCR / Form Recognizer helpers
│   └── visualize.py           # Detection and OCR visualization helpers
├── PaddleOCR/                 # PaddleOCR inference modules
├── parseq/                    # PARSeq scene text recognition module
├── GFPGAN/                    # GFPGAN super-resolution module
├── yolov10/                   # YOLOv10 object detection package
├── notebook_space/            # Experimentation & inference Jupyter notebooks
├── docker-shiba-ai/           # Docker Compose deployment configuration
├── main.py                    # FastAPI server entrypoint (/ocr-cad)
├── cli_ocr.py                 # Batch CLI inference over assets/*.png
├── cli_1flie.py               # Single-file CLI script
├── train.py                   # Training entrypoint
├── test_request.py            # API request test script
├── Dockerfile                 # Container image (Python 3.9 + Uvicorn on port 8962)
└── requirements.txt           # Python dependencies
```

---

## Setup & Usage

### 1. Install Dependencies

```bash
pip install -r requirements.txt
pip install yolov10/.
```

Ensure the required model weights (such as `GFPGAN/experiments/pretrained_models/GFPGANv1.3.pth`, `weight/best_draw.pt`, `weight/v10x_1280.pt`, and `weight/dict.pkl`) and `.env` Azure credentials (if using Azure OCR/Document Intelligence) are placed in their expected paths.

### 2. Run the FastAPI Server

```bash
uvicorn main:app --host 0.0.0.0 --port 8962
```

- `GET /` — Health check endpoint
- `POST /ocr-cad` — Accepts an uploaded CAD image file and returns the generated Excel report (`result.xlsx`)

### 3. Run with Docker

```bash
docker build -t ocr-extract-cad .
docker run -p 8962:8962 ocr-extract-cad
```

### 4. Batch CLI Inference

Place input PNG drawings under `assets/` and run:

```bash
python cli_ocr.py
```

### 5. Notebooks

Interactive experimentation and evaluation notebooks are available in the root directory (`inference.ipynb`, `using_paddle.ipynb`, `using_doctr.ipynb`) and under `notebook_space/`.
