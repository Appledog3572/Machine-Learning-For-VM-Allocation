# One-time setup: needs JDK 17+ on PATH. Downloads Maven 3.9.9 into .tools/ if `mvn` is not installed.
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
if (-not (Get-Command java -ErrorAction SilentlyContinue)) { throw "JDK 17+ not found on PATH" }
if (-not (Get-Command mvn -ErrorAction SilentlyContinue) -and -not (Test-Path "$root\.tools\apache-maven-3.9.9\bin\mvn.cmd")) {
    New-Item -ItemType Directory -Force "$root\.tools" | Out-Null
    $zip = "$root\.tools\maven.zip"
    Invoke-WebRequest "https://archive.apache.org/dist/maven/maven-3/3.9.9/binaries/apache-maven-3.9.9-bin.zip" -OutFile $zip
    Expand-Archive $zip "$root\.tools" -Force
    Remove-Item $zip
}
& "$root\run.ps1" -Goal test
