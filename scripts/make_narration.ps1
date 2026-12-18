param(
    [Parameter(Mandatory = $true)][string]$Manifest,
    [string]$Voice = "Microsoft Zira Desktop",
    [int]$Rate = 1
)

Add-Type -AssemblyName System.Speech
$items = Get-Content -Raw -Encoding UTF8 $Manifest | ConvertFrom-Json
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.SelectVoice($Voice)
$synth.Rate = $Rate
foreach ($item in $items) {
    $synth.SetOutputToWaveFile([string]$item.wav)
    $synth.Speak([string]$item.text)
    $synth.SetOutputToNull()
    Write-Output ("narrated " + [string]$item.id)
}
$synth.Dispose()
