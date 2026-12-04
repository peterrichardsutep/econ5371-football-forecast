param()

$ErrorActionPreference = 'Stop'
$key = [Environment]::GetEnvironmentVariable('CFBD_API_KEY', 'User')
if ([string]::IsNullOrWhiteSpace($key)) { throw 'Set CFBD_API_KEY as a Windows User environment variable.' }
$headers = @{ Authorization = "Bearer $key" }
$base = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Join-Path $base 'raw\cfbd_api'
New-Item -ItemType Directory -Path $root -Force | Out-Null
$queries = @(
    @{ Name='recruiting_teams'; Path='recruiting/teams'; Years=2014..2025; Extra='' },
    @{ Name='player_returning'; Path='player/returning'; Years=2014..2025; Extra='' },
    @{ Name='team_talent'; Path='talent'; Years=2015..2025; Extra='' },
    @{ Name='coach_seasons'; Path='coaches/seasons'; Years=2013..2025; Extra='' },
    @{ Name='preseason_elo'; Path='ratings/elo'; Years=2014..2025; Extra='&preseason=true' }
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
$records | Export-Csv -LiteralPath (Join-Path $base 'CFBD_SOURCE_FILES.csv') -NoTypeInformation -Encoding UTF8
$records | Group-Object dataset | ForEach-Object { '{0}: {1} years, {2} rows' -f $_.Name, $_.Count, (($_.Group | Measure-Object -Property rows -Sum).Sum) }
