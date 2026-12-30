# Installs Terminal Open Source on Windows. Nothing is needed before: no Python, no git, no administrator password.
#   irm https://github.com/@REPO@/releases/latest/download/install.ps1 | iex
# Everything goes in %USERPROFILE%\TerminalOpenSource. The user's work goes in %USERPROFILE%\.terminal-open-source and is never touched here.
& {
  $ErrorActionPreference = 'Stop'
  $ProgressPreference = 'SilentlyContinue'
  [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
  $files = if ($env:OPENTERMINAL_FILES) { $env:OPENTERMINAL_FILES } else { 'https://github.com/@REPO@/releases/latest/download' }
  $app = if ($env:OPENTERMINAL_APP) { $env:OPENTERMINAL_APP } else { Join-Path $HOME 'TerminalOpenSource' }
  $tmp = Join-Path ([IO.Path]::GetTempPath()) ([Guid]::NewGuid())
  New-Item -ItemType Directory -Force $tmp, "$app\bin", "$app\versions" | Out-Null
  function Get-Part($name) {
    if ($files.StartsWith('file://')) { Copy-Item (Join-Path $files.Substring(7) $name) "$tmp\$name" }
    else { Invoke-WebRequest -UseBasicParsing "$files/$name" -OutFile "$tmp\$name" }
  }
  function Invoke-Step { $exe, $rest = $args; & $exe @rest; if ($LASTEXITCODE) { throw "L'installation s'est arretee ($exe, code $LASTEXITCODE)." } }
  try {
    Write-Host "`n1/4  Preparation"
    Get-Part VERSION; Get-Part SHA256SUMS
    $v = (Get-Content "$tmp\VERSION" -Raw).Trim()
    if ($v -notmatch '^\d+\.\d+\.\d+$') { throw 'Version illisible, reessaie plus tard.' }
    if (-not (Test-Path "$app\bin\uv.exe")) {
      $env:UV_INSTALL_DIR = "$app\bin"; $env:UV_NO_MODIFY_PATH = '1'; $env:INSTALLER_NO_MODIFY_PATH = '1'
      Invoke-WebRequest -UseBasicParsing https://astral.sh/uv/install.ps1 -OutFile "$tmp\uv.ps1"
      Invoke-Step powershell -NoProfile -ExecutionPolicy Bypass -File "$tmp\uv.ps1"
    }
    Write-Host "`n2/4  Telechargement de la version $v"
    $wheel = "terminal_open_source-$v-py3-none-any.whl"
    $sums = @{}; Get-Content "$tmp\SHA256SUMS" | Where-Object { $_.Trim() } | ForEach-Object { $a = $_ -split '\s+'; $sums[$a[1]] = $a[0] }
    foreach ($f in $wheel, 'requirements.lock', 'start.cmd') {
      Get-Part $f
      if ((Get-FileHash "$tmp\$f" -Algorithm SHA256).Hash -ne $sums[$f]) { throw "Le fichier $f recu n'est pas celui qui a ete publie. Rien n'a ete installe." }
    }
    Write-Host "`n3/4  Installation (une a trois minutes)"
    $env:UV_PYTHON_INSTALL_DIR = "$app\python"; $env:UV_CACHE_DIR = "$app\cache"
    if (Test-Path "$app\versions\$v") { Remove-Item -Recurse -Force "$app\versions\$v" }
    Invoke-Step "$app\bin\uv.exe" venv --quiet --python 3.12 --managed-python "$app\versions\$v"
    Invoke-Step "$app\bin\uv.exe" pip install --quiet --python "$app\versions\$v\Scripts\python.exe" --constraint "$tmp\requirements.lock" "$tmp\$wheel"
    New-Item -ItemType Directory "$tmp\home" | Out-Null
    $env:OPENTERMINAL_HOME = "$tmp\home"
    Invoke-Step "$app\versions\$v\Scripts\python.exe" -m openterminal --check
    Remove-Item Env:OPENTERMINAL_HOME
    Copy-Item "$tmp\start.cmd" "$app\start.cmd" -Force
    [IO.File]::WriteAllText("$app\current.txt", $v)
    Write-Host "`n4/4  Raccourci"
    $link = Join-Path ([Environment]::GetFolderPath('Desktop')) 'Terminal Open Source.lnk'
    $s = (New-Object -ComObject WScript.Shell).CreateShortcut($link)
    $s.TargetPath = "$app\start.cmd"; $s.WorkingDirectory = $app; $s.Save()
    Write-Host "`nC'est installe. Pour l'ouvrir : le raccourci Terminal Open Source sur le bureau."
  } finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }
  if (-not $env:OPENTERMINAL_NO_START) { Start-Process "$app\start.cmd" -WorkingDirectory $app }
}
