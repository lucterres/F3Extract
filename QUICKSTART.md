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
