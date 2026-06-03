# 🔬 Análise de Retinografia com Inteligência Artificial para Detecção de Glaucoma

Aplicação web para análise automatizada de imagens de retinografia utilizando Inteligência Artificial baseada na arquitetura **ConvNeXt**. O sistema realiza a avaliação de suspeita de glaucoma, identifica sinais morfológicos relevantes e fornece mecanismos de explicabilidade por meio de mapas de atenção (**Grad-CAM**).

O objetivo é oferecer uma ferramenta de apoio à triagem e pesquisa, permitindo uma interpretação mais transparente das decisões do modelo de aprendizado profundo.

---

## ✨ Funcionalidades

### 📊 Classificação de Glaucoma

* Estima a probabilidade de suspeita de glaucoma a partir de imagens de fundo de olho.
* Inferência rápida utilizando modelo ConvNeXt treinado para classificação de retinografias.

### 🔍 Explicabilidade com Grad-CAM

* Geração automática de mapas de calor para destacar as regiões mais relevantes para a decisão da IA.
* Comparação interativa entre a imagem original e o mapa Grad-CAM por meio de um controle deslizante (slider).

### 🩺 Detecção de Sinais Clínicos

Identificação automática de características frequentemente associadas ao glaucoma, incluindo:

* Escavação aumentada do disco óptico;
* Assimetria entre escavações;
* Hemorragias de disco óptico;
* Alterações na camada de fibras nervosas;
* Outros sinais morfológicos relevantes.

### 🏗️ Arquitetura Modular

* Frontend desenvolvido em HTML, CSS e JavaScript.
* Backend implementado em Python com FastAPI.
* Estrutura desacoplada que facilita manutenção, escalabilidade e integração com outros sistemas.

---

## 📂 Estrutura do Projeto

```text
glaucoma-app/
│
├── index.html              # Interface web (Frontend)
├── style.css               # Estilos da aplicação
├── server.py               # API FastAPI
├── model_utils.py          # Modelo ConvNeXt e Grad-CAM
├── config.py               # Configurações globais
├── utils.py                # Funções auxiliares
├── requirements.txt        # Dependências Python
│
└── models/
    ├── convnext_tiny.json  # Configuração do modelo
    └── convnext_tiny.pt    # Pesos treinados
```

---

## ⚙️ Pré-requisitos

* Python 3.8 ou superior
* Ambiente virtual Python (recomendado)

> **Importante:** Antes da execução, certifique-se de que a pasta `models/` contém os arquivos de configuração (`.json`) e os pesos treinados (`.pt`) definidos em `config.py`.

---

## 🚀 Instalação e Execução

### 1. Clonar o repositório

```bash
git clone https://github.com/tiagopessoalima/glaucoma-app.git
cd glaucoma-app
```

### 2. Criar e ativar um ambiente virtual (opcional, recomendado)

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/macOS**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Instalar as dependências

```bash
pip install -r requirements.txt
```

### 4. Iniciar o servidor

```bash
python server.py
```

Após a inicialização, a API estará disponível em:

```text
http://localhost:8000
```

### 5. Abrir a interface web

Abra o arquivo `index.html` diretamente em seu navegador.

Não é necessário executar um servidor web para o frontend.

---

## 🖥️ Como Utilizar

1. Selecione uma imagem de retinografia.
2. Aguarde o processamento pelo modelo de IA.
3. Visualize a probabilidade estimada de glaucoma.
4. Analise os sinais morfológicos detectados.
5. Utilize o slider interativo para comparar a imagem original com o mapa Grad-CAM.

---

## ⚠️ Aviso Importante

Este software é destinado exclusivamente a fins de pesquisa, ensino, demonstração e triagem preliminar.

Os resultados fornecidos não constituem diagnóstico médico e não substituem a avaliação realizada por um médico oftalmologista. Qualquer suspeita de glaucoma deve ser confirmada por meio de exames clínicos apropriados e acompanhamento especializado.

---

## 📜 Licença

Este projeto é disponibilizado para fins acadêmicos e de pesquisa. Consulte o arquivo `LICENSE` para mais informações sobre os termos de utilização.
