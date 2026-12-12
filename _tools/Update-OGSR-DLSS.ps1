# Windows x64. Update only the existing NVIDIA runtime in an OGSR installation.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$GameRoot,
    [string]$Archive,
    [switch]$Rollback
)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath $GameRoot).ProviderPath
$target = Join-Path $root 'bin_x64'
$backup = Join-Path $root 'backup-nvidia-2.14.16'
$source = Join-Path $backup 'release'
$original = Join-Path $backup 'original'
$names = 'nvngx_dlss.dll','nvngx_dlssd.dll','nvngx_dlssg.dll','sl.common.dll','sl.interposer.dll',
         'sl.dlss.dll','sl.dlss_g.dll','sl.reflex.dll','sl.pcl.dll'
if (!(Test-Path -LiteralPath "$target\xrEngine_VK.exe" -PathType Leaf)) { throw 'Expected bin_x64\xrEngine_VK.exe' }
if (Get-Process -Name xrEngine_VK -ErrorAction SilentlyContinue | Where-Object Path -eq "$target\xrEngine_VK.exe") {
    throw 'Close this OGSR installation before updating.'
}
function Get-DllHash($dir, $name) {
    (Get-FileHash -LiteralPath "$dir\$name" -Algorithm SHA256).Hash
}
function Copy-VerifiedDll($from, $to, $name) {
    Copy-Item -LiteralPath "$from\$name" -Destination "$to\$name" -Force
    if ((Get-DllHash $from $name) -ne (Get-DllHash $to $name)) { throw "Copy failed for $name" }
}
if (!(Test-Path -LiteralPath $backup)) {
    if ($Rollback) { throw 'Backup missing' }
    foreach ($name in $names) { $null = Get-DllHash $target $name }
    $stage = Join-Path $root ('.nvidia-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path "$stage\release","$stage\original" -Force | Out-Null
    try {
        if (!$Archive) {
            $Archive = "$stage\sdk.zip"
            $uri = 'https://github.com/NVIDIA-RTX/Streamline/releases/download/v2.14.16/streamline-sdk-v2.14.16.zip'
            Invoke-WebRequest -Uri $uri -OutFile $Archive -UseBasicParsing
        }
        $expected = '32041e51db0cab709a271b72a352281b690c2abbd669a827809401a5dd23956b'
        if ((Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash -ne $expected) { throw 'Wrong SDK checksum' }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $zip = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $Archive).ProviderPath)
        try {
            $rows = foreach ($name in $names) {
                [IO.Compression.ZipFileExtensions]::ExtractToFile($zip.GetEntry("bin/x64/$name"), "$stage\release\$name")
                Copy-VerifiedDll $target "$stage\original" $name
                [pscustomobject]@{ Name=$name; Original=(Get-DllHash "$stage\original" $name); Release=(Get-DllHash "$stage\release" $name) }
            }
        } finally { $zip.Dispose() }
        if (Test-Path -LiteralPath "$stage\sdk.zip") { Remove-Item -LiteralPath "$stage\sdk.zip" }
        $rows | Export-Csv -LiteralPath "$stage\hashes.csv" -NoTypeInformation
        [IO.Directory]::Move($stage, $backup)
    } finally {
        if ((Test-Path -LiteralPath $stage) -and ([IO.Path]::GetDirectoryName($stage) -eq $root)) {
            Remove-Item -LiteralPath $stage -Recurse -Force
        }
    }
}
$rows = Import-Csv -LiteralPath "$backup\hashes.csv"
$from = if ($Rollback) { $original } else { $source }
$undo = if ($Rollback) { $source } else { $original }
$pending = foreach ($name in $names) {
    $row = $rows | Where-Object Name -eq $name
    if ((Get-DllHash $original $name) -ne $row.Original -or (Get-DllHash $source $name) -ne $row.Release) {
        throw "Backup checksum mismatch for $name"
    }
    $sig = Get-AuthenticodeSignature -LiteralPath "$source\$name"
    if ($sig.Status -ne 'Valid' -or $sig.SignerCertificate.Subject -notmatch 'NVIDIA Corporation') {
        throw "Signature error for $name"
    }
    $current = Get-DllHash $target $name
    if ($current -notin @($row.Original, $row.Release)) { throw "Unexpected installed version of $name" }
    if ($current -ne (Get-DllHash $from $name)) { $name }
}
$changed = @()
try {
    foreach ($name in $pending) {
        $changed += $name
        Copy-VerifiedDll $from $target $name
    }
} catch {
    foreach ($name in $changed) {
        try { Copy-VerifiedDll $undo $target $name } catch { Write-Warning "Restore $name manually from $undo" }
    }
    throw
}
foreach ($name in $names) { "$name $((Get-Item -LiteralPath "$target\$name").VersionInfo.FileVersion)" }
