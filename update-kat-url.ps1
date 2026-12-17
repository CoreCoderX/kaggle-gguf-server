# update-kat-url.ps1
# Point OpenCode's "Kaggle KAT" provider at a new Cloudflare tunnel URL.
#
# Usage:
#   .\update-kat-url.ps1 https://example-words-here.trycloudflare.com
#   .\update-kat-url.ps1 https://example-words-here.trycloudflare.com -Token sk-your-secret
#
# Accepts the base URL with or without a trailing /v1.
# -Token is optional and defaults to sk-local; pass the same value you gave
# gguf_setup.py --token so the OpenCode config and the live check match.

param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Url,
    [string]$Token = 'sk-local'
)

$ErrorActionPreference = 'Stop'

$cfg = Join-Path $env:USERPROFILE '.config\opencode\opencode.json'
if (-not (Test-Path $cfg)) { throw "Config not found: $cfg" }

$Url = $Url.Trim().TrimEnd('/')
if ($Url -notmatch '^https?://') { throw "URL must start with http:// or https://" }
if ($Url -notmatch '/v1$') { $Url = "$Url/v1" }

$Token = $Token.Trim()
if ($Token -notmatch '^[A-Za-z0-9._~+/=-]{1,256}$') {
    throw "Token must be 1-256 chars from A-Z a-z 0-9 . _ ~ + / = - (no spaces or quotes)"
}

$raw = Get-Content $cfg -Raw
# Only touch the kaggle-kat provider block; other providers have their own keys.
$marker = $raw.IndexOf('"kaggle-kat"')
if ($marker -lt 0) { throw "Provider kaggle-kat not found in $cfg" }
$head = $raw.Substring(0, $marker)
$tail = $raw.Substring($marker)

$pattern = '("baseURL"\s*:\s*")https?://[^"]*trycloudflare[^"]*(")'
if ($tail -notmatch $pattern) { throw "No trycloudflare baseURL found under kaggle-kat in $cfg" }

$newTail = [regex]::Replace($tail, $pattern, "`${1}$Url`${2}")
$keyPattern = '("apiKey"\s*:\s*")[^"]*(")'
if ($newTail -match $keyPattern) {
    $newTail = [regex]::Replace($newTail, $keyPattern, "`${1}$Token`${2}")
} else {
    Write-Warning "No apiKey field under kaggle-kat; token not written to config."
}
$new = $head + $newTail

if ($new -eq $raw) {
    Write-Host "Config already points at $Url with the same token"
} else {
    Copy-Item $cfg "$cfg.bak" -Force
    Set-Content -Path $cfg -Value $new -NoNewline
    Write-Host "Updated baseURL -> $Url"
    Write-Host "Updated apiKey  -> $Token"
    Write-Host "Backup: $cfg.bak"
}

# sanity check that the file is still valid JSON
$null = Get-Content $cfg -Raw | ConvertFrom-Json
Write-Host "Config JSON: valid"

# live check against the tunnel
try {
    $r = Invoke-RestMethod -Uri "$Url/models" -Headers @{ Authorization = "Bearer $Token" } -TimeoutSec 20
    Write-Host "Tunnel reachable: $($r.models.Count) model(s) reported"
} catch {
    Write-Warning "Tunnel not reachable yet: $($_.Exception.Message)"
    Write-Host "If the notebook is still loading, wait and re-run this script."
}
