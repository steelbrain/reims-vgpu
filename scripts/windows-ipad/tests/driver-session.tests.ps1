#requires -Version 7.0
# Run in an unelevated PowerShell 7. All device and service operations use in-memory fixtures.
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../driver-session.ps1')).Path
$tokens = $null
$errors = $null
$null = [Management.Automation.Language.Parser]::ParseFile($source, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw $errors[0].Message }
. $source -Recover

function Assert($Condition, [string]$Message) { if (-not $Condition) { throw $Message } }
function Expect-Failure([scriptblock]$Action, [string]$Pattern) {
    $message = $null
    try { & $Action } catch { $message = $_.Exception.Message }
    Assert ($message -like $Pattern) "Expected failure '$Pattern', got '$message'"
}

$originals = [ordered]@{
    UpperFilters = @{ Kind = 'MultiString'; Value = @() }
    LowerFilters = @{ Kind = 'MultiString'; Value = @('first', 'AppleLowerFilter', 'last') }
    OriginalConfigurationValue = @{ Kind = 'ExpandString'; Value = '%example%' }
    AltConfigurationValue = @{ Kind = 'Absent'; Value = $null }
    EnumeratorClass = @{ Kind = 'Binary'; Value = @(12, 0, 255) }
}
$journal = @{
    Version = 1; Cookie = ('a' * 32); Stage = 'device'
    Id = 'USB\VID_05AC&PID_12AB\FIXTURE'; Driver = '{88bae032-5a81-49f0-bc3d-a4ff138216d6}\0001'
    Original = $originals
}
function Copy-Object($Value) { [Management.Automation.PSSerializer]::Deserialize([Management.Automation.PSSerializer]::Serialize($Value, 8)) }

# Round-trip the actual journal and registry value APIs in a private, disposable HKCU key.
function Test-RegistryRoundTrip {
    $path = 'Software\Reims-Ipad-Test-' + [guid]::NewGuid().ToString('N')
    $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($path)
    function Open-JournalKey([switch]$Create) { [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey($path, $true) }
    try {
        $cases = @($originals.Values) + @(
            @{ Kind = 'None'; Value = [byte[]](3, 0, 1) },
            @{ Kind = 'DWord'; Value = [int]::MinValue },
            @{ Kind = 'QWord'; Value = [long]::MaxValue },
            @{ Kind = 'String'; Value = '2025-10-12T17:22:06Z' }
        )
        foreach ($sample in $cases) {
            Write-KeyValue $key 'Sample' $sample
            Assert (Test-SameValue $sample (Read-KeyValue $key 'Sample')) "registry round-trip $($sample.Kind)"
            $snapshot = Copy-Object $journal
            $snapshot.Original.OriginalConfigurationValue = $sample
            Save-Journal $snapshot
            Assert (Test-SameValue (Read-Journal).Original.OriginalConfigurationValue $sample) "journal round-trip $($sample.Kind)"
        }
        Clear-Journal
        Assert ($null -eq (Read-Journal)) 'journal clearance'
    } finally { $key.Dispose(); [Microsoft.Win32.Registry]::CurrentUser.DeleteSubKey($path) }
}
Test-RegistryRoundTrip

# Exercise the real logon ACL, PID check and protocol without launching an elevated process.
function Test-PrivatePipe {
    Initialize-Native
    $owner = [Diagnostics.Process]::GetCurrentProcess()
    $token = [guid]::NewGuid().ToString('N')
    $server = Open-SessionPipe $owner $token
    $client = [IO.Pipes.NamedPipeClientStream]::new('.', "reims-ipad-$token", 'InOut', 'Asynchronous')
    try {
        $pending = $server.WaitForConnectionAsync()
        $client.Connect(2000)
        Assert ($pending.Wait(2000) -and [ReimsIpad]::IsClient($server, $PID) -and -not [ReimsIpad]::IsClient($server, 0)) 'pipe client PID'
        $reader = [IO.StreamReader]::new($client)
        Send-Status $server 'selected' @{ hub_port = 4 }
        $message = ConvertFrom-Json $reader.ReadLine()
        Assert ($message.state -ceq 'selected' -and $message.hub_port -eq 4) 'pipe status'
        $client.WriteByte([byte][char]'B')
        Assert ((Wait-Signal $server $owner 'B') -ceq 'B') 'begin signal'
        $client.WriteByte([byte][char]'X')
        Expect-Failure { Wait-Signal $server $owner 'P' } '*Unexpected USB helper request*'
        $client.WriteByte([byte][char]'R')
        Assert ((Wait-Signal $server $owner 'P') -ceq 'R') 'early release'
        Assert ((Wait-Signal $server @{ HasExited = $true } 'P') -ceq 'R') 'parent exit while waiting'
    } finally { $client.Dispose(); $server.Dispose(); $owner.Dispose() }
}
Test-PrivatePipe

$directory = [IO.Directory]::CreateDirectory([IO.Path]::Combine([IO.Path]::GetTempPath(), 'reims-ipad-test-' + [guid]::NewGuid().ToString('N')))
$file = [IO.Path]::Combine($directory.FullName, 'libusb0.sys')
try {
    [IO.File]::WriteAllBytes($file, [byte[]]::new(99224))
    Expect-Failure { Read-DriverBytes $directory.FullName } '*differs from the released*'
} finally { [IO.File]::Delete($file); $directory.Delete() }
function Reset-Fixture {
    $script:values = Copy-Object $originals
    $script:journal = Copy-Object $journal
    $script:journal.Stage = 'device'
    $script:present = $true
    $script:restarts = 0
    $script:hardwareWrites = 0
    $script:removed = $false
    $script:saved = $null
}
function Assert-DeviceIdentity($Journal) {}
function Assert-ExclusiveUse($Journal) {}
function Read-DeviceValue($Journal, $Name) { $script:values[$Name] }
function Write-DeviceValue($Journal, $Name, $Value) {
    $script:hardwareWrites++
    $script:values[$Name] = Copy-Object $Value
}
function Restart-Selected($Journal, [switch]$AllowAbsent) {
    if ($script:present) { $script:restarts++ }
    elseif (-not $AllowAbsent) { throw 'fixture unplugged' }
}
function Assert-FilterStack($Journal, $Expected, [switch]$AllowAbsent) {}
function Save-Journal($Journal) { $script:saved = Copy-Object $Journal }
function Clear-Journal { $script:saved = $null }

# Exercise real ownership checks with fake SCM/registry and filesystem endpoints.
$realRemove = ${function:Remove-OwnedDriver}
function Remove-OwnedDriver($Journal) { $script:removed = $true }

Reset-Fixture
Set-SessionConfiguration $journal 'probe'
Assert ($values.UpperFilters.Value -contains 'libusb0') 'missing upper filter'
Assert (($values.LowerFilters.Value -join ',') -ceq 'first,last') 'changed neighboring filters'
Assert ($values.OriginalConfigurationValue.Value -eq 2 -and $values.AltConfigurationValue.Value -eq 0) 'probe phase'
Set-SessionConfiguration $journal 'switch'
Assert ($values.OriginalConfigurationValue.Value -eq 4 -and $values.AltConfigurationValue.Value -eq 2) 'switch phase'
$script:present = $false
Restore-Transaction $journal
foreach ($name in $originals.Keys) { Assert (Test-SameValue $values[$name] $originals[$name]) "restore $name" }
Assert ($restarts -eq 0 -and $removed -and $null -eq $saved) 'unplugged rollback did not finish'

# The journal precedes file/service creation and every device mutation. Replay from each cut point.
foreach ($count in 0..5) {
    Reset-Fixture
    $plan = Get-SettingsPlan $journal 'probe'
    foreach ($name in @($plan.Keys | Select-Object -First $count)) { $values[$name] = $plan[$name] }
    Restore-Transaction (Copy-Object $journal)
    foreach ($name in $originals.Keys) { Assert (Test-SameValue $values[$name] $originals[$name]) "crash after $count/$name" }
    Assert ($removed -and $null -eq $saved) "crash after $count kept resources"
}
Reset-Fixture
$journal.Stage = 'prepared'
Restore-Transaction $journal
Assert ($restarts -eq 0 -and $hardwareWrites -eq 0 -and $removed) 'preparation touched the device'
Reset-Fixture
Set-SessionConfiguration $journal 'probe'
$values.UpperFilters = @{ Kind = 'MultiString'; Value = @('external-filter') }
Expect-Failure { Restore-Transaction $journal } '*changed outside*'
Assert ($values.UpperFilters.Value[0] -eq 'external-filter' -and -not $removed) 'changed a foreign filter'

Reset-Fixture
Set-SessionConfiguration $journal 'probe'
Set-SessionConfiguration $journal 'switch'
$script:first = $true
function Restart-Selected($Journal, [switch]$AllowAbsent) {
    if ($script:first) { $script:first = $false; throw 'fixture restart failed' }
    $script:restarts++
}
Expect-Failure { Restore-Transaction $journal } '*fixture restart failed*'
Assert (-not $removed) 'removed the running driver before a successful restart'
Restore-Transaction $journal
Assert ($removed -and $restarts -eq 1) 'restart failure could not be retried'

Set-Item Function:Remove-OwnedDriver $realRemove
$script:service = @{ Type = 1; Start = 3; ImagePath = 'System32\drivers\foreign.sys' }
$script:foreignUse = $false
$script:stopped = $false
$script:deleted = $false
function Read-FilterService { $script:service }
function Assert-ExclusiveUse($Journal) { if ($script:foreignUse) { throw 'fixture shared filter' } }
function Remove-FilterService { $script:stopped = $true; $script:service = $null }
function Remove-SessionImage($Journal) { $script:deleted = $true }
Expect-Failure { Remove-OwnedDriver $journal } '*another installation*'
Assert (-not $stopped -and -not $deleted) 'touched a foreign service'
$service.ImagePath = Get-ImagePath $journal
$script:foreignUse = $true
Expect-Failure { Remove-OwnedDriver $journal } '*shared filter*'
Assert (-not $stopped -and -not $deleted) 'removed a shared service'
$script:foreignUse = $false
Remove-OwnedDriver $journal
Remove-OwnedDriver $journal
Assert ($stopped -and $deleted) 'could not replay owned removal'

Write-Output 'Windows iPad driver transaction fixtures passed.'
