"""
=============================================================================
Arquivo: config.py
Descrição: Parâmetros e Configurações Globais

Este arquivo centraliza todas as "regras" do projeto. Aqui definimos os 
caminhos dos modelos, a escolha do hardware (CPU ou GPU), os limiares 
matemáticos (thresholds) de decisão clínica e as traduções. Qualquer 
mudança de regra de negócio deve ser feita aqui.
=============================================================================
"""

import torch
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

@dataclass
class Config:
    DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CFG_PATH: Path = Path("./models/convnext_tiny.json")
    WEIGHTS_PATH: Path = Path("./models/convnext_tiny.pt")
    
    RG_THRESHOLD: float = 0.508
    FEATURE_THRESHOLDS: Tuple[float, ...] = (
        0.508, 0.37, 0.614, 0.676, 0.697, 
        0.75, 0.754, 0.171, 0.531, 0.814
    )
    
    FEATURE_LABELS_PT: Dict[str, str] = None
    EXAMPLE_FILES: list = None

    def __post_init__(self):
        self.FEATURE_LABELS_PT = {
            "appearance neuroretinal rim superiorly": "Anel neuro‑retiniano superior",
            "appearance neuroretinal rim inferiorly": "Anel neuro‑retiniano inferior",
            "retinal nerve fiber layer defect superiorly": "Defeito CFN superior",
            "retinal nerve fiber layer defect inferiorly": "Defeito CFN inferior",
            "baring of the circumlinear vessel superiorly": "Exposição vaso circunlinear sup.",
            "baring of the circumlinear vessel inferiorly": "Exposição vaso circunlinear inf.",
            "nasalization of the vessel trunk": "Nasalização do tronco vascular",
            "disc hemorrhages": "Hemorragias de disco",
            "laminar dots": "Pontos laminares",
            "large cup": "Escavação aumentada",
        }
        self.EXAMPLE_FILES = [f"examples/{i}.jpg" for i in range(8)]

cfg = Config()
CSS_PATH = Path("./style.css")