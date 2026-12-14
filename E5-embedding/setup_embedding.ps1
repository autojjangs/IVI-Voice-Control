$ErrorActionPreference = 'Stop'
$installRoot = Join-Path $env:LOCALAPPDATA 'DriveScript'
$venv = Join-Path $installRoot 'embedding-venv'
$python = Join-Path $venv 'Scripts/python.exe'
$revision = '614241f622f53c4eeff9890bdc4f31cfecc418b3'
$modelDir = Join-Path $installRoot "models/multilingual-e5-small/$revision"
if (-not (Test-Path -LiteralPath $python)) {
    py -3.11 -m venv $venv
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 venv creation failed.' }
}
& $python -m pip install 'onnxruntime==1.23.2' 'tokenizers==0.22.1' 'numpy==2.2.6'
if ($LASTEXITCODE -ne 0) { throw 'Embedding runtime installation failed.' }
New-Item -ItemType Directory -Path $modelDir -Force | Out-Null
foreach ($name in @('model.onnx', 'tokenizer.json')) {
    $target = Join-Path $modelDir $name
    if (Test-Path -LiteralPath $target) { continue }
    $url = "https://huggingface.co/intfloat/multilingual-e5-small/resolve/$revision/onnx/$name"
    curl.exe --fail --location --retry 3 --silent --show-error --output "$target.part" $url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $name" }
    Move-Item -LiteralPath "$target.part" -Destination $target
}
Write-Output "Installed multilingual-e5-small at $modelDir"
