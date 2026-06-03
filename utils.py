"""
=============================================================================
Arquivo: utils.py
Descrição: Pré-processamento de Imagens e funções auxiliares

Este módulo contém funções utilitárias que não dependem da IA. Sua função 
é preparar as imagens: carregar as imagens de forma segura, recortar as 
bordas pretas inúteis das retinografias e realizar conversões de formato.
=============================================================================
"""

import base64
import io
import cv2
import numpy as np
from PIL import Image
from typing import Union
from albumentations import Compose, Normalize
from albumentations.pytorch import ToTensorV2

def crop_black_borders(img: np.ndarray, threshold: int = 7) -> np.ndarray:
    """Corta as bordas pretas de uma imagem retinográfica."""
    if img.ndim == 2:
        mask = img > threshold
        return img[np.ix_(mask.any(1), mask.any(0))]
    elif img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        mask = gray > threshold
        coords = np.ix_(mask.any(1), mask.any(0))
        if img[coords].size == 0:
            return img
        return np.stack([img[..., c][coords] for c in range(3)], axis=-1)
    return img

def load_image(image_input: Union[str, Image.Image, dict, None]) -> Image.Image:
    """Carrega e padroniza a entrada para o formato PIL Image RGB."""
    if image_input is None:
        raise ValueError("Nenhuma imagem fornecida.")
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    if isinstance(image_input, str):
        return Image.open(image_input).convert("RGB")
    if isinstance(image_input, dict) and image_input.get("path"):
        return Image.open(image_input["path"]).convert("RGB")
    raise ValueError("Formato de arquivo não suportado.")

def pil_to_base64(pil_img: Image.Image) -> str:
    """Converte imagem PIL para string Base64 para uso no HTML."""
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

# Pipeline de transformação do modelo
TEST_TRANSFORM = Compose([
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])