# F3Extract

Pipeline em Python para extrair tiles sísmicos do dataset Netherlands Offshore F3 Block (F3 Demo 2023), com:

- leitura de SEG-Y com geometria irregular
- extração de tiles 240x240
- rotação de 90 graus (padrão: ligada)
- resize para 256x256
- split de treino/teste por inline ou crossline
- protocolo do paper: amostragem uniforme por crossline (196 treino / 50 teste)

## Requisitos

- Windows + PowerShell
- Python no venv do projeto: `.venv`
- Arquivo SEG-Y (exemplo usado):
  - `D:\dataset\F3_Demo_2023\F3_Demo_2023\Rawdata\Seismic_data.sgy`

## Instalação

```powershell
& "D:\0Code\_phdSeismic\F3Extract\.venv\Scripts\python.exe" -m pip install segyio numpy Pillow tqdm scipy
```

## Uso Rápido

### 1. Split do paper (recomendado)

196 crosslines para treino e 50 para teste, com amostragem uniforme:

```powershell
& "D:\0Code\_phdSeismic\F3Extract\.venv\Scripts\python.exe" extract_tiles.py `
  --segy "D:\dataset\F3_Demo_2023\F3_Demo_2023\Rawdata\Seismic_data.sgy" `
  --out tiles_paper_split `
  --paper-split `
  --save-png
```

### 2. Split por intervalo (modo original)

```powershell
& "D:\0Code\_phdSeismic\F3Extract\.venv\Scripts\python.exe" extract_tiles.py `
  --segy "D:\dataset\F3_Demo_2023\F3_Demo_2023\Rawdata\Seismic_data.sgy" `
  --out tiles_range_split `
  --split-mode range `
  --split-axis inline `
  --train-start 100 --train-end 400 `
  --test-start 401 --test-end 750 `
  --save-png
```

## Principais argumentos

- `--paper-split`: aplica protocolo fixo do paper (uniform + crossline + 196/50)
- `--split-mode {range,uniform}`
- `--split-axis {inline,crossline}`
- `--train-count`, `--test-count` (no modo uniform)
- `--tile-size` (default 240)
- `--target-size` (default 256)
- `--stride` (default = tile-size)
- `--rotate-90` / `--no-rotate-90`
- `--save-png`

## Estrutura de saída

```text
<out>/
  train/
    npy/
    png/   # quando --save-png
  test/
    npy/
    png/   # quando --save-png
```

## Observações

- O script suporta SEG-Y com bins faltantes; esses pontos são tratados durante a normalização.
- Para reproduzir exatamente seus últimos experimentos, use `--paper-split --save-png`.
