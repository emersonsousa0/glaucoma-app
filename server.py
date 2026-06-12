"""
=============================================================================
Arquivo: server.py
Descrição: Servidor Backend (API FastAPI)

Atua como a ponte de comunicação (API) entre a página Web e a IA.
Ele escuta as requisições na porta local, recebe a foto que o usuário
escolheu no navegador, envia para as funções do PyTorch e devolve os
resultados (probabilidades e imagens do mapa de calor) empacotados em JSON.
=============================================================================
"""

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
from PIL import Image
import io

from config import cfg
from utils import crop_black_borders, TEST_TRANSFORM, pil_to_base64
from model_utils import model, generate_gradcam_overlay
from priority_queue import PriorityQueue

app = FastAPI()

fila = PriorityQueue()


# ==========================
# CORS
# ==========================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================
# ENDPOINTS DA FILA
# ==========================

@app.get("/api/fila")
def obter_fila():
    return fila.listar()


@app.post("/api/chamar-proximo")
def chamar_proximo():

    paciente = fila.chamar_proximo()

    if paciente is None:
        return {
            "erro": "Fila vazia"
        }

    return paciente


# ==========================
# UPLOAD + IA + INSERÇÃO NA HEAP
# ==========================

@app.post("/api/upload")
async def upload_exame(
    nome: str = Form(...),
    idade: int = Form(...),
    file: UploadFile = File(...)
):

    # Ler imagem enviada
    img_bytes = await file.read()

    pil_img = Image.open(
        io.BytesIO(img_bytes)
    ).convert("RGB")

    # Pré-processamento
    np_img = crop_black_borders(
        np.array(pil_img)
    )

    img_size = model.model_cfg.get(
        "IMG_SIZE",
        224
    )

    np_img_resized = cv2.resize(
        np_img,
        (img_size, img_size)
    )

    # Inferência
    tensor = TEST_TRANSFORM(
        image=np_img_resized
    )["image"].unsqueeze(0)

    avg_output = model.predict(tensor)

    rg_prob = float(avg_output[0])

    # Inserir na fila
    fila.inserir(
        nome,
        idade,
        rg_prob
    )

    return {
        "status": "inserido",
        "nome": nome,
        "idade": idade,
        "risco": rg_prob
    }


# ==========================
# ENDPOINT ORIGINAL
# ==========================

@app.post("/predict")
async def predict_api(file: UploadFile = File(...)):

    # 1. Ler a imagem enviada pela página HTML
    img_bytes = await file.read()

    pil_img = Image.open(
        io.BytesIO(img_bytes)
    ).convert("RGB")

    # 2. Pré-processamento
    np_img = crop_black_borders(
        np.array(pil_img)
    )

    img_size = model.model_cfg.get(
        "IMG_SIZE",
        224
    )

    np_img_resized = cv2.resize(
        np_img,
        (img_size, img_size)
    )

    # 3. Inferência do Modelo
    tensor = TEST_TRANSFORM(
        image=np_img_resized
    )["image"].unsqueeze(0)

    avg_output = model.predict(tensor)

    rg_prob = float(avg_output[0])
    just_probs = avg_output[1:]

    # 4. Preparar dicionário de sinais clínicos
    features_detected = {}

    for i, (eng, pt) in enumerate(
        cfg.FEATURE_LABELS_PT.items()
    ):
        features_detected[pt] = bool(
            just_probs[i] > cfg.FEATURE_THRESHOLDS[i]
        )

    # 5. Gerar Grad-CAM
    img_orig = Image.fromarray(
        np_img_resized.astype(np.uint8)
    )

    img_overlay = generate_gradcam_overlay(
        np_img_resized,
        tensor
    )

    return {
        "probabilidade": rg_prob,
        "limiar": cfg.RG_THRESHOLD,
        "positivo": rg_prob > cfg.RG_THRESHOLD,
        "sinais": features_detected,
        "imagem_original": pil_to_base64(img_orig),
        "imagem_gradcam": (
            pil_to_base64(img_overlay)
            if img_overlay
            else None
        )
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )