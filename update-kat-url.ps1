# update-kat-url.ps1
# Point OpenCode's "Kaggle KAT" provider at a new Cloudflare tunnel URL.
#
# Usage:
#   .\update-kat-url.ps1 https://example-words-here.trycloudflare.com
#
# Accepts the base URL with or without a trailing /v1.

param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Url
)

$ErrorActionPreference = 'Stop'

$cfg = Join-Path $env:USERPROFILE '.config\opencode\opencode.json'
if (-not (Test-Path $cfg)) { throw "Config not found: $cfg" }

$Url = $Url.Trim().TrimEnd('/')
if ($Url -notmatch '^https?://') { throw "URL must start with http:// or https://" }
if ($Url -notmatch '/v1$') { $Url = "$Url/v1" }

$raw = Get-Content $cfg -Raw
$pattern = '("baseURL"\s*:\s*")https?://[^"]*trycloudflare[^"]*(")'
if ($raw -notmatch $pattern) { throw "No trycloudflare baseURL found in $cfg" }

$new = [regex]::Replace($raw, $pattern, "`${1}$Url`${2}")
if ($new -eq $raw) {
    Write-Host "Config already points at $Url"
} else {
    Copy-Item $cfg "$cfg.bak" -Force
    Set-Content -Path $cfg -Value $new -NoNewline
    Write-Host "Updated baseURL -> $Url"
    Write-Host "Backup: $cfg.bak"
}

# sanity check that the file is still valid JSON
$null = Get-Content $cfg -Raw | ConvertFrom-Json
Write-Host "Config JSON: valid"

# live check against the tunnel
try {
    $r = Invoke-RestMethod -Uri "$Url/models" -Headers @{ Authorization = 'Bearer sk-local' } -TimeoutSec 20
    Write-Host "Tunnel reachable: $($r.models.Count) model(s) reported"
} catch {
    Write-Warning "Tunnel not reachable yet: $($_.Exception.Message)"
    Write-Host "If the notebook is still loading, wait and re-run this script."
}
