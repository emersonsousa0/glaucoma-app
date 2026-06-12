# 🔬 Análise de Retinografia com Inteligência Artificial para Detecção de Glaucoma

Aplicação web para análise automatizada de imagens de retinografia utilizando Inteligência Artificial baseada na arquitetura **ConvNeXt**. O sistema realiza a avaliação de suspeita de glaucoma, identifica sinais morfológicos relevantes e fornece mecanismos de explicabilidade por meio de mapas de atenção (**Grad-CAM**).

Além da análise por IA, o sistema utiliza uma **Fila de Prioridade baseada em Heap**, permitindo organizar automaticamente os pacientes conforme o risco estimado pelo modelo, priorizando aqueles com maior probabilidade de glaucoma.

O objetivo é oferecer uma ferramenta de apoio à triagem e pesquisa, permitindo uma interpretação mais transparente das decisões do modelo de aprendizado profundo.

---

# ✨ Funcionalidades

## 📊 Classificação de Glaucoma

- Estima a probabilidade de suspeita de glaucoma a partir de imagens de fundo de olho.
- Inferência rápida utilizando modelo ConvNeXt treinado para classificação de retinografias.

## 🔍 Explicabilidade com Grad-CAM

- Geração automática de mapas de calor para destacar as regiões mais relevantes para a decisão da IA.
- Comparação interativa entre a imagem original e o mapa Grad-CAM por meio de um controle deslizante (slider).

## 🩺 Detecção de Sinais Clínicos

Identificação automática de características frequentemente associadas ao glaucoma, incluindo:

- Escavação aumentada do disco óptico;
- Assimetria entre escavações;
- Hemorragias de disco óptico;
- Alterações na camada de fibras nervosas;
- Outros sinais morfológicos relevantes.

## 🚑 Fila de Prioridade

- Organização automática dos pacientes por risco utilizando Heap.
- Inserção dinâmica de novos pacientes.
- Remoção do paciente de maior prioridade.
- Consulta da fila ordenada do maior para o menor risco.

## 🏗️ Arquitetura Modular

- Frontend desenvolvido em HTML, CSS e JavaScript.
- Backend implementado em Python com FastAPI.
- Modelo de IA ConvNeXt para classificação.
- Estrutura desacoplada para facilitar manutenção e evolução do sistema.

---

# 📂 Estrutura do Projeto

```text
glaucoma-app/
│
├── index.html              # Interface Web
├── style.css               # Estilos da aplicação
├── server.py               # API FastAPI
├── priority_queue.py       # Heap (Fila de Prioridade)
├── model_utils.py          # Modelo ConvNeXt e Grad-CAM
├── config.py               # Configurações globais
├── utils.py                # Funções auxiliares
├── requirements.txt        # Dependências Python
├── README.md
│
└── models/
    ├── convnext_tiny.json  # Configuração do modelo
    └── convnext_tiny.pt    # Pesos treinados
```

---

# ⚙️ Pré-requisitos

- Python 3.8 ou superior
- Ambiente virtual Python (recomendado)

> Antes da execução, certifique-se de que a pasta `models/` contém os arquivos `convnext_tiny.json` e `convnext_tiny.pt`.

---

# 🚀 Instalação e Execução

## 1. Clonar o repositório

```bash
git clone https://github.com/tiagopessoalima/glaucoma-app.git
cd glaucoma-app
```

## 2. Criar ambiente virtual (opcional)

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux/macOS

```bash
python -m venv venv
source venv/bin/activate
```

## 3. Instalar dependências

```bash
pip install -r requirements.txt
```

## 4. Iniciar o servidor

```bash
python server.py
```

Após a inicialização:

```
http://localhost:8000
```

## 5. Abrir a interface

Abra o arquivo:

```
index.html
```

em qualquer navegador.

---

# 📡 Endpoints da API

| Método | Endpoint | Descrição |
|---------|----------|-----------|
| GET | `/api/fila` | Retorna a fila de pacientes ordenada do maior risco para o menor. |
| POST | `/api/upload` | Recebe nome, idade e imagem da retinografia, calcula o risco e insere o paciente na fila de prioridade. |
| POST | `/api/chamar-proximo` | Remove e retorna o paciente de maior prioridade da fila. |
| POST | `/predict` | Realiza a análise da retinografia, retornando probabilidade, sinais clínicos e mapa Grad-CAM. |

---

# 🗂️ Estrutura de Dados

O sistema utiliza uma **Heap (Fila de Prioridade)** para organizar automaticamente os pacientes conforme a probabilidade de glaucoma retornada pelo modelo de Inteligência Artificial.

A prioridade é calculada utilizando o risco estimado pelo modelo ConvNeXt, garantindo que pacientes mais críticos sejam atendidos primeiro.

A implementação encontra-se no arquivo:

```
priority_queue.py
```

---

# 🖥️ Como Utilizar

1. Informe o nome do paciente.
2. Informe a idade.
3. Selecione uma imagem de retinografia.
4. Envie o exame para análise.
5. Aguarde o processamento do modelo de IA.
6. Visualize a probabilidade de glaucoma.
7. Analise os sinais morfológicos detectados.
8. Compare a imagem original com o mapa Grad-CAM.
9. Consulte a fila de prioridade dos pacientes.

---

# ⚠️ Aviso Importante

Este software é destinado exclusivamente para fins de pesquisa, ensino, demonstração e triagem preliminar.

Os resultados fornecidos não constituem diagnóstico médico e não substituem a avaliação realizada por um médico oftalmologista. Qualquer suspeita de glaucoma deve ser confirmada por exames clínicos apropriados e acompanhamento especializado.

---

# 📜 Licença

Este projeto é disponibilizado para fins acadêmicos e de pesquisa. Consulte o arquivo `LICENSE` para mais informações sobre os termos de utilização.