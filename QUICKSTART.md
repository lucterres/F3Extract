# Quickstart

## 1) Preparar ambiente (uma vez)

No PowerShell, na pasta do projeto:

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r requirements.txt
```

## 2) Rodar com o split do paper (196/50 por crossline)

```powershell
& ".\.venv\Scripts\python.exe" extract_tiles.py `
  --segy "D:\dataset\F3_Demo_2023\F3_Demo_2023\Rawdata\Seismic_data.sgy" `
  --out tiles_paper_split `
  --paper-split `
  --save-png
```

## 3) Visualizar tiles PNG

Exemplo de pasta gerada:

- `tiles_paper_split\train\png`
- `tiles_paper_split\test\png`

Abra qualquer imagem, por exemplo:

- `tiles_paper_split\train\png\tile_000000.png`

## 4) Opções úteis

Desligar rotação de 90 graus:

```powershell
& ".\.venv\Scripts\python.exe" extract_tiles.py `
  --segy "D:\dataset\F3_Demo_2023\F3_Demo_2023\Rawdata\Seismic_data.sgy" `
  --out tiles_no_rot `
  --paper-split `
  --no-rotate-90 `
  --save-png
```

Modo uniforme customizado:

```powershell
& ".\.venv\Scripts\python.exe" extract_tiles.py `
  --segy "D:\dataset\F3_Demo_2023\F3_Demo_2023\Rawdata\Seismic_data.sgy" `
  --out tiles_uniform_custom `
  --split-mode uniform `
  --split-axis crossline `
  --train-count 196 `
  --test-count 50 `
  --save-png
```

## 5) Upscale de tiles aleatórios (NetherlandsF3)

Seleciona 50 imagens PNG aleatórias de `tiles_inlines` e salva versões 101×101 em `tiles_inlines_upscaled`:

```powershell
& ".\.venv\Scripts\python.exe" upscale_random_tiles.py
```

Parâmetros opcionais:

| Argumento | Padrão | Descrição |
|---|---|---|
| `--src` | `D:\dataset\NetherlandsF3\tiles_inlines` | Pasta de origem com PNGs |
| `--out` | `D:\dataset\NetherlandsF3\tiles_inlines_upscaled` | Pasta de saída |
| `--num-images` | `50` | Quantidade de imagens a amostrar |
| `--size` | `101` | Lado da imagem de saída (pixels) |
| `--seed` | _(nenhuma)_ | Semente para amostragem reprodutível |

Exemplo com seed e tamanho customizados:

```powershell
& ".\.venv\Scripts\python.exe" upscale_random_tiles.py `
  --src "D:\dataset\NetherlandsF3\tiles_inlines" `
  --out "D:\dataset\NetherlandsF3\tiles_inlines_upscaled" `
  --num-images 50 `
  --size 101 `
  --seed 42
```
