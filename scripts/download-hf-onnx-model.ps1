<#
.SYNOPSIS
Downloads an ONNX model and its local Hugging Face tokenizer assets into a Semantix package directory.

.EXAMPLE
./scripts/download-hf-onnx-model.ps1 `
  -Repository Xenova/all-MiniLM-L6-v2 `
  -ModelFile onnx/model.onnx `
  -OutputDirectory .\models\all-minilm-l6-v2 `
  -ModelId all-minilm-l6-v2 `
  -Decoder embedding-mean-pool

.NOTES
For a private or gated model, pass -Token $env:HF_TOKEN. The token is sent only
as an HTTPS Authorization header and is never written to disk by this script.
#>
[CmdletBinding(SupportsShouldProcess)]
param(
    # Hugging Face model repository in owner/name form.
    [Parameter(Mandatory)]
    [ValidatePattern('^[^/\s]+/[^/\s]+$')]
    [string]$Repository,

    # Relative ONNX file path in the repository, such as onnx/model.onnx.
    [Parameter(Mandatory)]
    [string]$ModelFile,

    # Destination Semantix package directory.
    [Parameter(Mandatory)]
    [string]$OutputDirectory,

    # Identifier written to a newly generated model.toml.
    [string]$ModelId = (Split-Path -Leaf $OutputDirectory),

    # Version written to a newly generated model.toml.
    [string]$ModelVersion = '0.1.0',

    # Semantix decoder written to a newly generated model.toml.
    [string]$Decoder = 'tensor',

    # Hub revision: a branch, tag, or full commit SHA.
    [string]$Revision = 'main',

    # Optional Hugging Face access token for private or gated repositories.
    [string]$Token,

    # Skip tokenizer assets for non-text models or raw-tensor workflows.
    [switch]$NoTokenizer,

    # Fail if optional metadata files are unavailable.
    [switch]$RequireMetadata,

    # Additional relative files to download, such as onnx/model_quantized.onnx.
    [string[]]$AdditionalFile = @(),

    # Replace existing downloaded files and model.toml.
    [switch]$Force,

    # Regenerate model.toml from the downloaded ONNX graph without re-downloading files.
    [switch]$RefreshManifest,

    # Repository root used to invoke Semantix's ONNX inspector.
    [string]$ProjectDirectory = (Split-Path -Parent $PSScriptRoot),

    # Do not inspect the ONNX graph; write only a minimal starter manifest.
    [switch]$SkipGraphInspection
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Assert-SafeRelativePath {
    param([Parameter(Mandatory)][string]$Path)

    if ([System.IO.Path]::IsPathRooted($Path) -or $Path -match '(^|[\\/])\.\.([\\/]|$)') {
        throw "Repository file path must be relative and must not contain '..': $Path"
    }
}

function Get-HubUrl {
    param([Parameter(Mandatory)][string]$RelativePath)

    $encodedRevision = [System.Uri]::EscapeDataString($Revision)
    $encodedPath = (($RelativePath -split '[\\/]') | ForEach-Object {
        [System.Uri]::EscapeDataString($_)
    }) -join '/'
    "https://huggingface.co/$Repository/resolve/$encodedRevision/$encodedPath"
}

function Get-LocalPath {
    param([Parameter(Mandatory)][string]$RelativePath)

    Join-Path $packageRoot ($RelativePath -replace '/', [System.IO.Path]::DirectorySeparatorChar)
}

function Get-HubFile {
    param(
        [Parameter(Mandatory)][string]$RelativePath,
        [Parameter(Mandatory)][bool]$Required
    )

    Assert-SafeRelativePath $RelativePath
    $destination = Get-LocalPath $RelativePath
    if ((Test-Path -LiteralPath $destination) -and -not $Force) {
        Write-Host "Keeping existing $RelativePath"
        return $true
    }

    $directory = Split-Path -Parent $destination
    $url = Get-HubUrl $RelativePath
    if (-not $PSCmdlet.ShouldProcess($destination, "Download $url")) {
        return $false
    }
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
    $temporary = "$destination.partial"
    try {
        $request = @{ Uri = $url; OutFile = $temporary; MaximumRedirection = 10 }
        if ($Token) { $request.Headers = @{ Authorization = "Bearer $Token" } }
        Invoke-WebRequest @request
        if (-not (Test-Path -LiteralPath $temporary) -or (Get-Item -LiteralPath $temporary).Length -eq 0) {
            throw "Hugging Face returned an empty file for $RelativePath"
        }
        Move-Item -LiteralPath $temporary -Destination $destination -Force
        Write-Host "Downloaded $RelativePath"
        return $true
    } catch {
        Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue
        if ($Required) { throw }
        Write-Warning "Optional file '$RelativePath' was not downloaded: $($_.Exception.Message)"
        return $false
    }
}

function ConvertTo-TomlString {
    param([Parameter(Mandatory)][string]$Value)

    '"' + $Value.Replace('\', '\\').Replace('"', '\"') + '"'
}

function Get-GraphContract {
    param([Parameter(Mandatory)][string]$ModelPath)

    if ($SkipGraphInspection) { return $null }
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        Write-Warning 'Cargo is unavailable; writing a minimal model.toml without graph I/O declarations.'
        return $null
    }
    if (-not (Test-Path -LiteralPath (Join-Path $ProjectDirectory 'Cargo.toml'))) {
        Write-Warning "No Semantix Cargo workspace found at '$ProjectDirectory'; writing a minimal model.toml without graph I/O declarations."
        return $null
    }
    Push-Location $ProjectDirectory
    try {
        $json = (& cargo run --quiet -p semantix-cli -- inspect-onnx $ModelPath 2>$null | Out-String)
        if (-not $json.Trim()) { throw 'Semantix ONNX inspection did not return a model contract.' }
        return $json | ConvertFrom-Json
    } catch {
        Write-Warning "Could not inspect the ONNX graph: $($_.Exception.Message). Writing a minimal model.toml."
        return $null
    } finally {
        Pop-Location
    }
}

function Add-IoSection {
    param(
        [Parameter(Mandatory)]$Items,
        [Parameter(Mandatory)][string]$Section
    )

    foreach ($item in $Items) {
        $manifestLines.Add('')
        $manifestLines.Add("[[$Section]]")
        $manifestLines.Add("name = $(ConvertTo-TomlString $item.name)")
        $hasOnlyFixedDimensions = $item.shape.Count -gt 0 -and @($item.shape | Where-Object { $null -eq $_ }).Count -eq 0
        if ($hasOnlyFixedDimensions) {
            $manifestLines.Add("shape = [$($item.shape -join ', ')]")
        }
    }
}

Assert-SafeRelativePath $ModelFile
foreach ($file in $AdditionalFile) { Assert-SafeRelativePath $file }

$packageRoot = [System.IO.Path]::GetFullPath($OutputDirectory)
if ($PSCmdlet.ShouldProcess($packageRoot, 'Create Semantix package directory')) {
    New-Item -ItemType Directory -Force -Path $packageRoot | Out-Null
}

Get-HubFile -RelativePath $ModelFile -Required $true | Out-Null
foreach ($file in $AdditionalFile) { Get-HubFile -RelativePath $file -Required $true | Out-Null }

if (-not $NoTokenizer) {
    Get-HubFile -RelativePath 'tokenizer.json' -Required $true | Out-Null
}
foreach ($file in @('config.json', 'tokenizer_config.json', 'special_tokens_map.json')) {
    Get-HubFile -RelativePath $file -Required $RequireMetadata | Out-Null
}

$manifestPath = Join-Path $packageRoot 'model.toml'
if ((Test-Path -LiteralPath $manifestPath) -and -not $Force -and -not $RefreshManifest) {
    Write-Host 'Keeping existing model.toml'
} elseif ($PSCmdlet.ShouldProcess($manifestPath, 'Write starter Semantix package manifest')) {
    $contract = Get-GraphContract (Get-LocalPath $ModelFile)
    $adapter = if ($NoTokenizer) { 'raw' } else { 'hf-tokenizer' }
    $manifestLines = [System.Collections.Generic.List[string]]::new()
    $manifestLines.Add("adapter = $(ConvertTo-TomlString $adapter)")
    $manifestLines.Add("decoder = $(ConvertTo-TomlString $Decoder)")
    $manifestLines.Add('')
    $manifestLines.Add('[model]')
    $manifestLines.Add("id = $(ConvertTo-TomlString $ModelId)")
    $manifestLines.Add("version = $(ConvertTo-TomlString $ModelVersion)")
    $manifestLines.Add("path = $(ConvertTo-TomlString ($ModelFile -replace '\\', '/'))")
    $manifestLines.Add('format = "onnx"')
    if ($contract) {
        Add-IoSection -Items $contract.inputs -Section 'inputs'
        Add-IoSection -Items $contract.outputs -Section 'outputs'
        Write-Host 'Wrote model.toml with ONNX graph I/O declarations'
    } else {
        Write-Warning 'Wrote a minimal model.toml. Run inspect-onnx and add [[inputs]] and [[outputs]] before execution.'
    }
    Set-Content -LiteralPath $manifestPath -Value ($manifestLines -join [Environment]::NewLine) -NoNewline
}

Write-Host ''
Write-Host 'Inspect the downloaded graph if you need to review its I/O contract:'
Write-Host "cargo run -p semantix-cli -- inspect-onnx `"$(Get-LocalPath $ModelFile)`""
Write-Host "cargo run -p semantix-cli -- validate `"$packageRoot`""
