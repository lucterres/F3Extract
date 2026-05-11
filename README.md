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

## Diretórios gerados

| Diretório | Finalidade | Treino | Teste | Tamanho | PNG |
|---|---|---|---|---|---|
| `tiles_paper_split/` | Dataset principal — protocolo do paper | 392 tiles | 100 tiles | 256×256 | ✓ |
| `tiles_paper_split/cut101x101/` | Recortes 101×101 a partir do treino (4 por imagem, 75 imagens, seed 42) | 300 crops | — | 101×101 | ✓ |
| `tiles_smoke/` | Smoke test básico (sem PNG) | 3 tiles | 3 tiles | 256×256 | ✗ |
| `tiles_smoke_png/` | Smoke test com exportação PNG | 3 tiles | 3 tiles | 256×256 | ✓ |
| `tiles_smoke_rot90/` | Smoke test com rotação 90° e PNG | 3 tiles | 3 tiles | 256×256 | ✓ |
| `tiles_uniform_smoke/` | Smoke test do modo split uniforme | 4 tiles | 2 tiles | 256×256 | ✓ |

> **Nota:** os diretórios `tiles_smoke*` servem apenas para validar o pipeline; não devem ser usados em experimentos reais.

### Como os recortes `cut101x101` foram gerados

75 imagens sorteadas aleatoriamente (seed 42) de `tiles_paper_split/train/png`, com 4 recortes fixos por imagem:

| Quadrante | Offset (linha, coluna) |
|---|---|
| `_q0` | (0, 0) — superior-esquerdo |
| `_q1` | (0, 155) — superior-direito |
| `_q2` | (155, 0) — inferior-esquerdo |
| `_q3` | (155, 155) — inferior-direito |

## Observações

- O script suporta SEG-Y com bins faltantes; esses pontos são tratados durante a normalização.
- Para reproduzir exatamente seus últimos experimentos, use `--paper-split --save-png`.
- Os recortes `cut101x101` foram gerados com `upscale_random_tiles.py` (crop direto, sem redimensionamento).
