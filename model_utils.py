"""
=============================================================================
Arquivo: model_utils.py
Descrição: Inteligência Artificial e Explicabilidade

É responsável por instanciar a arquitetura do modelo (ConvNeXt), carregar os 
pesos aprendidos e rodar as predições matemáticas. Também abriga a lógica do 
Grad-CAM, que lê os neurônios da IA para gerar o mapa de calor visual.
=============================================================================
"""

import json
import cv2
import logging
import pickle
import numpy as np
import torch
import torch.nn as nn
import timm
from pathlib import Path
from typing import Optional
from PIL import Image
from config import cfg

class GlaucomaModel:
    def __init__(self, cfg_path: Path, weights_path: Path):
        try:
            with open(cfg_path) as f:
                self.model_cfg = json.load(f)
        except FileNotFoundError:
            logging.warning(f"Configuração não encontrada em {cfg_path}. Usando padrões.")
            self.model_cfg = {"model_name": "convnext_tiny", "IMG_SIZE": 224}
            
        self.model_cfg["checkpoint"] = str(weights_path)
        self.model = self._build_model()
        self.model.to(cfg.DEVICE)
        self.model.eval()

    def _build_model(self) -> nn.Module:
        model = timm.create_model(self.model_cfg["model_name"], pretrained=False, num_classes=11)
        model.head.fc = nn.Sequential(model.head.fc, nn.Sigmoid())
        
        try:
            state_dict = torch.load(self.model_cfg["checkpoint"], map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, TypeError):
            state_dict = torch.load(self.model_cfg["checkpoint"], map_location="cpu", weights_only=False)
        except FileNotFoundError:
            logging.error(f"Pesos do modelo não encontrados.")
            return model
            
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError:
            model.load_state_dict(state_dict, strict=False)
            model.head.fc.weight = nn.Parameter(state_dict["head.fc.0.weight"])
            model.head.fc.bias = nn.Parameter(state_dict["head.fc.0.bias"])
        return model

    @torch.no_grad()
    def predict(self, input_tensor: torch.Tensor) -> np.ndarray:
        return self.model(input_tensor.to(cfg.DEVICE)).squeeze(0).cpu().numpy()

# Inicializa o modelo globalmente
model = GlaucomaModel(cfg.CFG_PATH, cfg.WEIGHTS_PATH)

def generate_gradcam_overlay(np_img: np.ndarray, input_tensor: torch.Tensor) -> Optional[Image.Image]:
    """Calcula o mapa de ativação Grad-CAM."""
    target_layer = model.model.stages[-1]
    activations, gradients = {}, {}

    def forward_hook(module, inp, out): activations["value"] = out
    def backward_hook(module, grad_in, grad_out): gradients["value"] = grad_out[0]

    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        model.model.eval()
        with torch.enable_grad():
            output = model.model(input_tensor.to(cfg.DEVICE))
            model.model.zero_grad()
            output[0, 0].backward()

        acts = activations["value"].detach()
        grads = gradients["value"].detach()

        if acts.shape[1] <= acts.shape[-1]:
            weights = grads.mean(dim=(1, 2))[0]
            cam = (acts[0] * weights).sum(dim=-1)
        else:
            weights = grads.mean(dim=(2, 3))[0]
            cam = (acts[0] * weights[:, None, None]).sum(0)

        cam_np = cam.cpu().float().numpy()
        cam_np = np.maximum(cam_np, 0)
        cam_np /= cam_np.max() + 1e-8

        h, w = np_img.shape[:2]
        cam_resized = cv2.resize(cam_np, (w, h))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        overlay = (0.45 * np_img + 0.55 * heatmap).clip(0, 255).astype(np.uint8)
        return Image.fromarray(overlay)
    except Exception as e:
        logging.error(f"Erro ao computar Grad-CAM: {e}")
        return None
    finally:
        fwd_handle.remove()
        bwd_handle.remove()