param()

$ErrorActionPreference = 'Stop'
$key = [Environment]::GetEnvironmentVariable('CFBD_API_KEY', 'User')
if ([string]::IsNullOrWhiteSpace($key)) { throw 'CFBD_API_KEY is missing from Windows User variables.' }
$headers = @{ Authorization = "Bearer $key" }
$base = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Join-Path $base 'raw\cfbd_api'
$queries = @(
    @{ Name='prior_ppa'; Path='ppa/teams'; Years=2013..2024; Extra='&excludeGarbageTime=true' },
    @{ Name='prior_sp'; Path='ratings/sp'; Years=2013..2024; Extra='' },
    @{ Name='fbs_teams'; Path='teams/fbs'; Years=2013..2025; Extra='' },
    @{ Name='transfer_portal'; Path='player/portal'; Years=2021..2025; Extra='' }
)
$records = @()
foreach ($query in $queries) {
    $dir = Join-Path $root $query.Name
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    foreach ($year in $query.Years) {
        $file = Join-Path $dir ("{0}_{1}.json" -f $query.Name, $year)
        $url = 'https://api.collegefootballdata.com/{0}?year={1}{2}' -f $query.Path, $year, $query.Extra
        Invoke-WebRequest -Uri $url -Headers $headers -OutFile $file
        $data = Get-Content -LiteralPath $file -Raw | ConvertFrom-Json
        $records += [pscustomobject]@{
            dataset=$query.Name; year=$year; path="raw/cfbd_api/$($query.Name)/$($query.Name)_$year.json";
            rows=@($data).Count; bytes=(Get-Item -LiteralPath $file).Length;
            sha256=(Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant();
            url=$url; retrieved_utc=(Get-Date).ToUniversalTime().ToString('o')
        }
    }
}
$records | Export-Csv -LiteralPath (Join-Path $base 'CFBD_EXTRA_SOURCE_FILES.csv') -NoTypeInformation -Encoding UTF8
$records | Group-Object dataset | ForEach-Object { '{0}: {1} years, {2} rows' -f $_.Name, $_.Count, (($_.Group | Measure-Object -Property rows -Sum).Sum) }
