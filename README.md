# Multimodal Document-Layout Vision-Language & RAG Evaluation Pipeline

A compact, reproducible PyTorch pipeline combining **2D Spatial-Visual Layout Encoding** with **Dense Retrieval-Augmented Generation (RAG)** and an end-to-end evaluation suite for structured Document Visual Question Answering (DocVQA).

## Pipeline Stages
1. **Visual-Spatial Layout Encoder (`PyTorch`):** Fuses CNN visual patch representations with normalized 2D bounding-box coordinates `(x1, y1, x2, y2)`.
2. **Multimodal Dense Indexing:** Combines layout-visual vectors with character n-gram dense text representations for region-level retrieval.
3. **Evaluation Suite:** Reports **Layout Bounding-Box IoU**, **OCR Accuracy (`1 - CER`)**, **Retrieval `Recall@1` / `Recall@3`**, **Grounded QA `Token F1`**, and **Query Latency (ms)**.

## Quickstart
```bash
pip install torch numpy matplotlib
python pipeline.py