# Prepend Portable Git to PATH for this PowerShell session.
$gitBin = "E:\software\PortableGit\bin"
if (Test-Path "$gitBin\git.exe") {
    $env:Path = "$gitBin;$env:Path"
    Write-Host "Git: $(git --version)"
} else {
    Write-Error "Portable Git not found at $gitBin"
    exit 1
}
