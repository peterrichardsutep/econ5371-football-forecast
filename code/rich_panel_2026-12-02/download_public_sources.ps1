param(
    [string]$Commit = '5ae2695e0d2e87b8729d6d204bdb61de7901a7da'
)

$ErrorActionPreference = 'Stop'
$base = Split-Path -Parent $MyInvocation.MyCommand.Path
$raw = Join-Path $base 'raw'
$datasets = @(
    @{ Name = 'cfb_team_talent'; Years = 2014..2025 },
    @{ Name = 'cfb_returning_production'; Years = 2014..2025 },
    @{ Name = 'cfb_schedules'; Years = 2013..2025 }
)
$records = @()
foreach ($dataset in $datasets) {
    $directory = Join-Path $raw $dataset.Name
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    foreach ($year in $dataset.Years) {
        $filename = '{0}_{1}.parquet' -f $dataset.Name, $year
        $target = Join-Path $directory $filename
        $url = 'https://raw.githubusercontent.com/sportsdataverse/cfbfastR-cfb-data/{0}/cfb/{1}/parquet/{2}' -f $Commit, $dataset.Name, $filename
        Invoke-WebRequest -Uri $url -OutFile $target
        $hash = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash.ToLowerInvariant()
        $records += [pscustomobject]@{ dataset=$dataset.Name; year=$year; path="raw/$($dataset.Name)/$filename"; bytes=(Get-Item -LiteralPath $target).Length; sha256=$hash; url=$url; repository_commit=$Commit }
    }
}
$records | Export-Csv -LiteralPath (Join-Path $base 'SOURCE_FILES.csv') -NoTypeInformation -Encoding UTF8
$records | Group-Object dataset | ForEach-Object { '{0}: {1} files' -f $_.Name, $_.Count }
