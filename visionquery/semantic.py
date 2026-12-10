"""CLIP encoders and per-run FAISS indexes."""

import os
from pathlib import Path

import cv2
import numpy as np


class ClipEncoder:
    def __init__(self, settings):
        os.environ.setdefault("HF_HOME", str(settings.data_dir / "huggingface"))
        import torch
        from transformers import CLIPModel, CLIPProcessor

        torch.set_num_threads(settings.cpu_threads)
        self.torch = torch
        self.model = CLIPModel.from_pretrained(settings.clip_model, revision=settings.clip_revision).eval()
        self.processor = CLIPProcessor.from_pretrained(settings.clip_model, revision=settings.clip_revision)

    def images(self, images):
        rgb = [cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in images]
        inputs = self.processor(images=rgb, return_tensors="pt")
        with self.torch.inference_mode():
            features = self.model.get_image_features(**inputs)
        return features.numpy()

    def text(self, text):
        inputs = self.processor(text=[text], truncation=True, return_tensors="pt")
        with self.torch.inference_mode():
            features = self.model.get_text_features(**inputs)
        return features.numpy()


def normalize(vectors):
    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


class VectorIndex:
    def __init__(self, path: Path, dimension=None):
        import faiss

        self.faiss, self.path = faiss, path
        self.index = faiss.IndexFlatIP(dimension) if dimension else faiss.read_index(str(path))

    def add(self, vectors):
        first = self.index.ntotal
        self.index.add(normalize(vectors))
        return range(first, self.index.ntotal)

    def save(self):
        self.faiss.write_index(self.index, str(self.path))

    def search(self, vector, references, start, end, k):
        if not self.index.ntotal:
            return []
        # Filtering precedes top-K. A full score pass lets late ranges keep their best hits.
        scores, indices = self.index.search(normalize(vector), self.index.ntotal)
        chosen = []
        for score, idx in zip(scores[0], indices[0]):
            row = references.get(int(idx))
            if row is None or not start <= row["representative_time"] <= end:
                continue
            if any(abs(hit["representative_time"] - row["representative_time"]) < 2 for hit in chosen):
                continue
            chosen.append(dict(row, similarity=float(score)))
            if len(chosen) == k:
                break
        return chosen
