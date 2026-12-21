# LigaX: connect this Windows computer to a LigaX workspace.
#
# What this script does, in order:
#   1. Checks it runs as an administrator, which installing a Windows service needs, and finds the processor.
#   2. Downloads the LigaX program, ligax-node, for it over HTTPS.
#   3. Refuses the download unless its size and SHA-256 fingerprint match the values below. LigaX checked
#      them against its signed list of releases before it served this script.
#   4. Runs `ligax-node join`. That sends LigaX a public key made on this computer, the computer's name,
#      its system, processor and graphics card, and whether it is a laptop; the workspace's managers see
#      them. It then shows a match code and waits.
#   5. Installs nothing until a manager of the workspace types that code on the LigaX screen. If
#      they choose "Not this one", or nobody approves it within an hour, it deletes what it downloaded.
#   6. Once approved, copies the program to Program Files and installs it as a Windows service.
#   7. While it runs, it reports the computer's load about every 20 seconds (processor, graphics and memory
#      use, temperature, power draw, free disk space, whether it is on battery), which LigaX models it holds
#      and runs, the result of its own check of how large a model it can train or run and how fast, its
#      program version, and any limits or pause set on the computer itself. It does not open anyone's files
#      on the computer.
#
# The code in the command only lets this computer ask to join: it cannot read any data. After approval the
# program takes only orders and updates signed by LigaX, and runs a fixed list of actions: there is no
# remote shell.
#
# To remove it later, run in PowerShell as administrator:
#   & "$env:ProgramFiles\LigaX\ligax-node\ligax-node.exe" uninstall
#
# Run it as the LigaX screen shows it, in PowerShell as administrator:
#   $env:LIGAX_JOIN='<code>'; irm https://<LigaX>/install/machine.ps1 | iex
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
    Write-Host 'Joining LigaX...'
    & $program join $code
    if ($LASTEXITCODE -ne 0) { Stop-Install 'joining did not finish; the lines above say why.'; return }
  } finally {
    Remove-Item -Recurse -Force -Path $work -ErrorAction SilentlyContinue
  }
}
