# Chay evaluate.py --preview cho img800_s0 tren mot BAN SAO, roi ghep 3 o loi de so voi base_s0.
# Chay:  pwsh tools/preview_img800.ps1
#
# runs/img800_s0/ khong bi ghi de.
# Ban sao (checkpoint + eval_val.json moi) nam trong %TEMP%\n20_preview\.
# Anh nam trong runs/_val/img800_s0_preview_val/ (git bo qua).

$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
Set-Location (Split-Path $PSScriptRoot -Parent)

$source  = 'runs/img800_s0/weights/best.pt'
$data    = 'data/construction-ppe/data.yaml'
$copy    = Join-Path ([IO.Path]::GetTempPath()) 'n20_preview/img800_s0_preview'
$preview = 'runs/_val/img800_s0_preview_val'
$base    = 'runs/_val/base_s0_val'

foreach ($path in $source, $data, "$base/val_batch0_pred.jpg") {
    if (-not (Test-Path $path)) { throw "Khong tim thay $path" }
}

New-Item -ItemType Directory -Force "$copy/weights" | Out-Null
Copy-Item $source "$copy/weights/best.pt" -Force

# imgsz=800 duoc doc tu checkpoint.
python tools/evaluate.py $copy --data $data --preview
if ($LASTEXITCODE -ne 0) { throw "evaluate.py loi (exit $LASTEXITCODE)" }

# Cat dung o cua 3 loi trong REPORT muc 3 (luoi 4x4), ghep: base_s0 | img800_s0 | nhan.
@'
import sys
from PIL import Image, ImageDraw

base, new = sys.argv[1], sys.argv[2]
# (loi, so batch, hang, cot) - hang va cot dem tu 1
cases = [(1, 0, 3, 1), (2, 1, 1, 4), (3, 2, 4, 1)]

for n, batch, row, col in cases:
    sources = [("base_s0 pred", f"{base}/val_batch{batch}_pred.jpg"),
               ("img800_s0 pred", f"{new}/val_batch{batch}_pred.jpg"),
               ("labels", f"{new}/val_batch{batch}_labels.jpg")]
    tiles = []
    for title, path in sources:
        im = Image.open(path).convert("RGB")
        w, h = im.width / 4, im.height / 4
        tile = im.crop((round((col - 1) * w), round((row - 1) * h), round(col * w), round(row * h)))
        tiles.append((title, tile.resize((640, round(640 * tile.height / tile.width)))))
    sheet = Image.new("RGB", (640 * 3 + 20, max(t.height for _, t in tiles) + 24), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (title, tile) in enumerate(tiles):
        sheet.paste(tile, (i * 650, 24))
        draw.text((i * 650 + 6, 6), title, fill="black")
    out = f"{new}/compare_error{n}.jpg"
    sheet.save(out, quality=95)
    print(out)
'@ | python - $base $preview
if ($LASTEXITCODE -ne 0) { throw "ghep anh loi (exit $LASTEXITCODE)" }
