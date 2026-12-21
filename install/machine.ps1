# Installs ligax-node on Windows and joins this machine to a LigaX workspace, from PowerShell run as
# administrator:
#
#   $env:LIGAX_JOIN='<code>'; irm https://<LigaX>/install/machine.ps1 | iex
#
# LigaX's platform serves this file from its own address and fills in the three values below from the release
# list it checked itself against LigaX's release key (docs/release-list.md, "The install script"). This script
# downloads the program for this machine, refuses it unless its size and SHA-256 are the ones listed, and runs
# `ligax-node join`, which asks LigaX for approval and installs the service (it copies the program to Program
# Files itself). From its first start the program checks every later list and update against the release key
# built into it.
#
# Everything runs inside one script block, called on the last line: if the download of this script stops
# halfway, nothing runs. It never calls `exit`, which would close the window `iex` runs in.

& {
  $ErrorActionPreference = 'Stop'
  $ProgressPreference = 'SilentlyContinue'  # the progress bar makes Invoke-WebRequest many times slower
  $Address = '@@LIGAX_RELEASE_ADDRESS@@'
  $Version = '@@LIGAX_VERSION@@'
  # One line per build: <os>-<arch> <archive> <sha256> <size>
  $Builds = @'
@@LIGAX_BUILDS@@
'@

  function Stop-Install([string]$Why) {
    Write-Host "LigaX: $Why" -ForegroundColor Red
  }

  $code = $env:LIGAX_JOIN
  Remove-Item Env:\LIGAX_JOIN -ErrorAction SilentlyContinue  # the code is used once; it does not stay in the session
  if (-not $code) { Stop-Install 'no join code. Copy the whole command from the LigaX screen.'; return }
  if ($code -notmatch '^[A-Za-z0-9_-]{8,128}$') {
    Stop-Install 'the join code is not one LigaX gave. Copy the whole command from the LigaX screen.'; return
  }

  $principal = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
  if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Stop-Install 'installing the service needs an administrator: run PowerShell as administrator.'; return
  }

  # Under x64 emulation on an Arm PC, PROCESSOR_ARCHITEW6432 names the real processor.
  $cpu = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
  $arch = switch ($cpu) { 'AMD64' { 'amd64' } 'ARM64' { 'arm64' } default { $null } }
  if (-not $arch) { Stop-Install "LigaX has no build for a $cpu processor."; return }

  $line = ($Builds -split "`r?`n") | Where-Object { ($_ -split ' ')[0] -eq "windows-$arch" } | Select-Object -First 1
  if (-not $line) { Stop-Install "LigaX has no build for windows-$arch yet."; return }
  $null, $archive, $sum, $size = $line -split ' '
  $size = [int64]$size

  $work = Join-Path ([IO.Path]::GetTempPath()) ("ligax-" + [guid]::NewGuid().ToString('N'))
  New-Item -ItemType Directory -Path $work | Out-Null
  try {
    $file = Join-Path $work $archive
    Write-Host ("Downloading ligax-node $Version for windows-$arch ({0} MB)..." -f ([math]::Ceiling($size / 1MB)))
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    try {
      Invoke-WebRequest -UseBasicParsing -Uri "$Address/$archive" -OutFile $file
    } catch {
      Stop-Install 'the download failed. Check this machine can reach the internet, then run the command again.'; return
    }
    $got = (Get-Item $file).Length
    if ($got -ne $size) { Stop-Install "the download is $got bytes, not the $size LigaX listed. Nothing was installed."; return }
    if ((Get-FileHash -Algorithm SHA256 -Path $file).Hash.ToLowerInvariant() -ne $sum) {
      Stop-Install 'the download is not the build LigaX listed (its SHA-256 differs). Nothing was installed.'; return
    }
    Expand-Archive -Path $file -DestinationPath (Join-Path $work 'x')
    $program = Join-Path $work 'x\ligax-node.exe'
    Write-Host 'Joining LigaX. Compare the match code below with the one on the LigaX screen, then approve it there.'
    & $program join $code
    if ($LASTEXITCODE -ne 0) { Stop-Install 'joining did not finish; the lines above say why.'; return }
  } finally {
    Remove-Item -Recurse -Force -Path $work -ErrorAction SilentlyContinue
  }
}
