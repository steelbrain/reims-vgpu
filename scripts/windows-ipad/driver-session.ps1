#requires -Version 7.0
# Only the Windows driver transaction runs elevated. The caller owns the USB library, device
# transfers and network socket. A stale transaction is replayed on the next run or with -Recover.
[CmdletBinding(DefaultParameterSetName = 'Session')]
param(
    [Parameter(Mandatory, ParameterSetName = 'Session')][string]$DriverDir,
    [Parameter(Mandatory, ParameterSetName = 'Session')][ValidateRange(1, 2147483647)][int]$OwnerPid,
    [Parameter(Mandatory, ParameterSetName = 'Session')][ValidatePattern('\A[a-f0-9]{32}\z', Options = 'CultureInvariant')][string]$Token,
    [Parameter(Mandatory, ParameterSetName = 'Recover')][switch]$Recover
)

$ErrorActionPreference = 'Stop'
$script:settings = @('UpperFilters', 'LowerFilters', 'OriginalConfigurationValue', 'AltConfigurationValue', 'EnumeratorClass')
$script:idPattern = '\AUSB\\VID_05AC&PID_12AB\\[a-zA-Z0-9_&-]{1,160}\z'
$script:driverPattern = '\A\{88bae032-5a81-49f0-bc3d-a4ff138216d6\}\\[0-9]{4}\z'
$script:control = 'SYSTEM\CurrentControlSet'
$script:journalName = 'SOFTWARE\Reims.WindowsIpad'
# From libusb-win32-bin-1.4.0.2.zip, bin/amd64/libusb0.sys.
$script:driverSha256 = 'CDA0070FE4F7C5DE5D3BB06FA6D7E29E6F6740C0F2FA319FB5C1AF235D78D616'

function Refuse([string]$Message) { throw [System.ApplicationException]::new($Message) }

function Initialize-Native {
    if ('ReimsIpad' -as [type]) { return }
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Diagnostics;
using System.IO.Pipes;
using System.Runtime.InteropServices;
using System.Security.Principal;
using Microsoft.Win32.SafeHandles;

[assembly: DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
public static class ReimsIpad {
    [DllImport("cfgmgr32.dll", ExactSpelling=true, CharSet=CharSet.Unicode)]
    static extern uint CM_Locate_DevNodeW(out uint node, string id, uint flags);
    [DllImport("cfgmgr32.dll", ExactSpelling=true)]
    static extern uint CM_Set_DevNode_Registry_PropertyW(uint node, uint property, byte[] data, uint length, uint flags);
    [DllImport("cfgmgr32.dll", ExactSpelling=true)]
    static extern uint CM_Get_DevNode_Status(out uint status, out uint problem, uint node, uint flags);
    [StructLayout(LayoutKind.Sequential)]
    struct PropertyKey { public Guid Format; public uint Id; }
    [DllImport("cfgmgr32.dll", ExactSpelling=true)]
    static extern uint CM_Get_DevNode_PropertyW(uint node, ref PropertyKey key, out uint type,
        out long value, ref uint size, uint flags);
    [DllImport("cfgmgr32.dll", ExactSpelling=true, EntryPoint="CM_Get_DevNode_PropertyW")]
    static extern uint ReadProperty(uint node, ref PropertyKey key, out uint type,
        [Out] byte[] value, ref uint size, uint flags);
    [DllImport("advapi32.dll", SetLastError=true)]
    static extern bool OpenProcessToken(SafeProcessHandle process, uint access, out SafeAccessTokenHandle token);
    [DllImport("advapi32.dll", SetLastError=true)]
    static extern bool GetTokenInformation(SafeAccessTokenHandle token, int kind, IntPtr buffer, int size, out int length);
    [DllImport("kernel32.dll", SetLastError=true)]
    static extern bool GetNamedPipeClientProcessId(SafePipeHandle pipe, out uint pid);

    // CM_LOCATE_DEVNODE_NORMAL only finds present nodes. A phantom keeps its registry values.
    public static bool Present(string id) {
        uint rc = CM_Locate_DevNodeW(out uint node, id, 0);
        if (rc == 0x0d) return false; // CR_NO_SUCH_DEVNODE
        if (rc != 0) throw new ApplicationException("Windows could not query the iPad device node.");
        return true;
    }
    public static bool Started(string id) {
        return CM_Locate_DevNodeW(out uint n, id, 0) == 0 &&
            CM_Get_DevNode_Status(out uint flags, out uint problem, n, 0) == 0 && (flags & 8) != 0 && problem == 0;
    }
    public static long Arrival(string id) {
        var key = new PropertyKey { Format = new Guid("83da6326-97a6-4088-9453-a1923f573b29"), Id = 102 };
        uint size = 8;
        if (CM_Locate_DevNodeW(out uint node, id, 0) != 0) return 0;
        if (CM_Get_DevNode_PropertyW(node, ref key, out uint type, out long value, ref size, 0) != 0 ||
            type != 0x10 || size != 8) throw new ApplicationException("Windows could not read the iPad arrival time.");
        return value;
    }
    public static uint SetFilters(string id, uint property, byte[] data) {
        uint rc = CM_Locate_DevNodeW(out uint n, id, 1); // includes disconnected devices
        return rc == 0 ? CM_Set_DevNode_Registry_PropertyW(n, property, data, (uint)(data?.Length ?? 0), 0) : rc;
    }
    public static string[] Filters(string id, bool upper) {
        if (CM_Locate_DevNodeW(out uint node, id, 0) != 0) return null;
        var key = new PropertyKey { Format = new Guid("a45c254e-df1c-4efd-8020-67d146a850e0"), Id = upper ? 19u : 20u };
        uint size = 0;
        uint rc = ReadProperty(node, ref key, out uint type, null, ref size, 0);
        if (rc == 0x25) return Array.Empty<string>(); // CR_NO_SUCH_VALUE
        if (rc != 0x1a || size > 65536 || (size & 1) != 0) throw new ApplicationException("Could not read Windows filter properties.");
        var bytes = new byte[size];
        if (ReadProperty(node, ref key, out type, bytes, ref size, 0) != 0 || type != 0x2012)
            throw new ApplicationException("Unexpected Windows filter properties.");
        return System.Text.Encoding.Unicode.GetString(bytes, 0, (int)size).Split(new char[]{'\0'}, StringSplitOptions.RemoveEmptyEntries);
    }
    public static SecurityIdentifier LogonSid(Process owner) {
        if (!OpenProcessToken(owner.SafeHandle, 8, out var token)) throw new Win32Exception();
        using (token) {
            GetTokenInformation(token, 28, IntPtr.Zero, 0, out int size); // TokenLogonSid, TOKEN_GROUPS
            if (size <= 0) throw new Win32Exception();
            IntPtr data = Marshal.AllocHGlobal(size);
            try {
                if (!GetTokenInformation(token, 28, data, size, out size) || Marshal.ReadInt32(data) != 1)
                    throw new Win32Exception();
                return new SecurityIdentifier(Marshal.ReadIntPtr(data, IntPtr.Size));
            } finally { Marshal.FreeHGlobal(data); }
        }
    }
    public static bool IsClient(NamedPipeServerStream pipe, int expected) {
        return GetNamedPipeClientProcessId(pipe.SafePipeHandle, out uint pid) && pid == expected;
    }
    public static NamedPipeServerStream CreateAsOwner(Process owner, Func<NamedPipeServerStream> create) {
        if (!OpenProcessToken(owner.SafeHandle, 10, out var token)) throw new Win32Exception(); // QUERY | DUPLICATE
        using (token) return WindowsIdentity.RunImpersonated(token, create);
    }
}
'@
}

function Open-SessionPipe($Owner, [string]$Token) {
    if ($Owner.SessionId -ne [Diagnostics.Process]::GetCurrentProcess().SessionId -or $Owner.HasExited) {
        Refuse 'The requesting process left this Windows session.'
    }
    $logon = [ReimsIpad]::LogonSid($Owner).Value
    $security = [IO.Pipes.PipeSecurity]::new()
    # The client requests GENERIC_READ | GENERIC_WRITE. The logon SID identifies its session,
    # and both endpoints verify the other's process ID. Create at the caller's integrity level.
    $security.SetSecurityDescriptorSddlForm("D:P(D;;GA;;;NU)(A;;GA;;;BA)(A;;GA;;;SY)(A;;GRGW;;;$logon)")
    $options = [IO.Pipes.PipeOptions]::Asynchronous
    if ('FirstPipeInstance' -in [IO.Pipes.PipeOptions].GetEnumNames()) { $options = $options -bor [IO.Pipes.PipeOptions]::FirstPipeInstance }
    [ReimsIpad]::CreateAsOwner($Owner, {
        [IO.Pipes.NamedPipeServerStreamAcl]::Create("reims-ipad-$Token", 'InOut', 1, 'Byte', $options, 256, 4096, $security)
    })
}

function Send-Status($Pipe, [string]$State, $Fields = @{}) {
    $Fields.state = $State
    $line = (ConvertTo-Json -InputObject $Fields -Compress) + [char]10
    $data = [Text.Encoding]::UTF8.GetBytes($line)
    $Pipe.Write($data, 0, $data.Length)
}

function Wait-Signal($Pipe, $Owner, [char]$Expected, [string]$DeviceId = '', [long]$Arrival = 0) {
    $buffer = [byte[]]::new(1)
    $read = $Pipe.ReadAsync($buffer, 0, 1)
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $lastPresent = $clock.Elapsed
    $switched = $false
    while (-not $read.Wait(250)) {
        if ($Owner.HasExited) { return 'R' }
        if ($DeviceId) {
            # Apple's requested mode switch re-enumerates once. Monitor subsequent arrivals,
            # including a rapid unplug/replug between two polls.
            $now = [ReimsIpad]::Arrival($DeviceId)
            if ($now -ne 0) {
                if ($arrival -ne $now) {
                    if ($switched -or $clock.Elapsed.TotalSeconds -gt 20) { return 'R' }
                    $switched = $true
                    $arrival = $now
                }
                $lastPresent = $clock.Elapsed
            } elseif (($clock.Elapsed - $lastPresent).TotalSeconds -ge 5) { return 'R' }
        } elseif ($clock.Elapsed.TotalSeconds -ge 60) { Refuse 'The USB helper timed out during preparation.' }
    }
    if ($read.Result -eq 0 -or $Owner.HasExited -or $buffer[0] -eq [byte][char]'R') { return 'R' }
    if ($buffer[0] -ne [byte]$Expected) { Refuse 'Unexpected USB helper request.' }
    return [char]$buffer[0]
}

function Get-DeviceKey($Journal, [string]$Name) {
    switch ($Name) {
        'EnumeratorClass' { "$script:control\Control\Class\$($Journal.Driver)" }
        { $_ -in 'UpperFilters', 'LowerFilters' } { "$script:control\Enum\$($Journal.Id)" }
        { $_ -in 'OriginalConfigurationValue', 'AltConfigurationValue' } { "$script:control\Enum\$($Journal.Id)\Device Parameters" }
        default { Refuse 'Unknown driver property in recovery data.' }
    }
}

function Read-KeyValue($Key, [string]$Name) {
    if ($Key.GetValueNames() -notcontains $Name) { return @{ Kind = 'Absent'; Value = $null } }
    return @{
        Kind = $Key.GetValueKind($Name).ToString()
        Value = $Key.GetValue($Name, $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
    }
}

function Test-SameValue($A, $B) {
    if ($A.Kind -cne $B.Kind) { return $false }
    if ($A.Kind -ceq 'Absent') { return $true }
    $left = @($A.Value)
    $right = @($B.Value)
    if ($left.Count -ne $right.Count) { return $false }
    for ($i = 0; $i -lt $left.Count; $i++) {
        if (-not [string]::Equals([string]$left[$i], [string]$right[$i], [StringComparison]::Ordinal)) { return $false }
    }
    return $true
}

function Read-DeviceValue($Journal, $Name) {
    $key = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey((Get-DeviceKey $Journal $Name))
    if (-not $key) { Refuse 'The original device registry key is missing. Reconnect the same iPad and retry.' }
    try { Read-KeyValue $key $Name } finally { $key.Dispose() }
}

function Write-KeyValue($Key, $Name, $Setting) {
    if ($Setting.Kind -eq 'Absent') { $Key.DeleteValue($Name, $false); return }
    $value = switch ($Setting.Kind) {
        { $_ -in 'Binary', 'None' } { ,([byte[]]$Setting.Value) }
        'MultiString' { ,([string[]]$Setting.Value) }
        'DWord' { [int]$Setting.Value }
        'QWord' { [long]$Setting.Value }
        { $_ -in 'String', 'ExpandString' } { [string]$Setting.Value }
        default { Refuse 'Unrecognized registry value kind in recovery data.' }
    }
    $Key.SetValue($Name, $value, [Microsoft.Win32.RegistryValueKind]$Setting.Kind)
}

function Write-DeviceValue($Journal, $Name, $Setting) {
    if ($Name -in 'UpperFilters', 'LowerFilters') {
        $property = if ($Name -eq 'UpperFilters') { 0x12 } else { 0x13 }
        [byte[]]$data = $null
        if ($Setting.Kind -ne 'Absent') {
            $data = [Text.Encoding]::Unicode.GetBytes(($Setting.Value -join [char]0) + [char]0 + [char]0)
        }
        $rc = [ReimsIpad]::SetFilters($Journal.Id, $property, $data)
        $alreadyAbsent = $rc -eq 0x25 -and $Setting.Kind -eq 'Absent'
        if ($rc -ne 0 -and -not $alreadyAbsent -and [ReimsIpad]::Present($Journal.Id)) { Refuse "Windows rejected the iPad $Name change ($rc)." }
    }
    # Some stacks retain the raw value after Configuration Manager removes a PnP property.
    # Read it back. Open for writing only if an explicit raw restore is still necessary.
    if (-not (Test-SameValue (Read-DeviceValue $Journal $Name) $Setting)) {
        $key = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey((Get-DeviceKey $Journal $Name), $true)
        try { Write-KeyValue $key $Name $Setting; $key.Flush() } finally { if ($key) { $key.Dispose() } }
    }
    if (-not (Test-SameValue (Read-DeviceValue $Journal $Name) $Setting)) { Refuse "Windows did not retain the iPad $Name value." }
}

function Get-SettingsPlan($Journal, [string]$Phase) {
    $upper = @($Journal.Original.UpperFilters.Value | Where-Object { $null -ne $_ }) + 'libusb0'
    $lower = @($Journal.Original.LowerFilters.Value | Where-Object { $_ -ne 'AppleLowerFilter' })
    $plan = [ordered]@{
        UpperFilters = @{ Kind = 'MultiString'; Value = $upper }
        LowerFilters = if ($lower.Count) { @{ Kind = 'MultiString'; Value = $lower } } else { @{ Kind = 'Absent'; Value = $null } }
        OriginalConfigurationValue = @{ Kind = 'DWord'; Value = 2 }
        AltConfigurationValue = @{ Kind = 'DWord'; Value = 0 }
        EnumeratorClass = @{ Kind = 'Binary'; Value = @(2, 0, 0) }
    }
    if ($Phase -eq 'switch') {
        $plan.OriginalConfigurationValue.Value = 4
        $plan.AltConfigurationValue.Value = 2
    }
    return $plan
}

function Set-SessionConfiguration($Journal, [string]$Phase) {
    $probe = Get-SettingsPlan $Journal 'probe'
    $target = Get-SettingsPlan $Journal $Phase
    foreach ($name in $target.Keys) {
        $actual = Read-DeviceValue $Journal $name
        if (Test-SameValue $actual $target[$name]) { continue }
        $before = if ($Phase -eq 'probe') { $Journal.Original[$name] } else { $probe[$name] }
        if (-not (Test-SameValue $actual $before)) { Refuse "The iPad $name value changed outside this session." }
        Write-DeviceValue $Journal $name $target[$name]
    }
}

function Assert-DeviceIdentity($Journal) {
    if ($Journal.Id -notmatch $script:idPattern -or $Journal.Driver -notmatch $script:driverPattern) {
        Refuse 'Unexpected iPad instance or driver key.'
    }
    $key = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey("$script:control\Enum\$($Journal.Id)")
    if (-not $key) { Refuse 'Reconnect the original iPad so its saved driver settings can be restored.' }
    try {
        if ($key.GetValue('HardwareID') -notcontains 'USB\VID_05AC&PID_12AB&REV_0711' -or
            $key.GetValue('Service') -ne 'usbccgp' -or $key.GetValue('Driver') -ne $Journal.Driver) {
            Refuse 'The iPad or its Windows driver no longer matches the saved device.'
        }
    } finally { $key.Dispose() }
}

function Get-SelectedDevice {
    $parents = @(Get-PnpDevice -PresentOnly | Where-Object InstanceId -Match '^USB\\VID_05AC&PID_12AB\\')
    if ($parents.Count -ne 1 -or $parents[0].Status -ne 'OK') { Refuse 'Connect one supported seventh-generation iPad to Windows.' }
    $id = $parents[0].InstanceId
    if ($id -notmatch $script:idPattern) { Refuse 'Unsupported iPad device identity.' }
    $props = Get-PnpDeviceProperty -InstanceId $id -KeyName DEVPKEY_Device_Parent, DEVPKEY_Device_Address, DEVPKEY_Device_Driver
    $hub = ($props | Where-Object KeyName -eq 'DEVPKEY_Device_Parent').Data
    $port = ($props | Where-Object KeyName -eq 'DEVPKEY_Device_Address').Data
    $driver = ($props | Where-Object KeyName -eq 'DEVPKEY_Device_Driver').Data
    if (-not $hub -or $port -lt 1 -or $port -gt 255) { Refuse 'Windows did not identify the iPad USB hub and port.' }
    $selected = @{ Id = $id; Hub = $hub; Port = [int]$port; Driver = $driver }
    Assert-DeviceIdentity $selected
    $shared = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey('SOFTWARE\usbipd-win\Devices')
    if ($shared) {
        try {
            foreach ($name in $shared.GetSubKeyNames()) {
                $device = $shared.OpenSubKey($name)
                if (-not $device) { continue }
                try {
                    if ($device.GetValue('InstanceId') -eq $id) { Refuse 'Unshare this iPad in usbipd-win before using it here.' }
                } finally { $device.Dispose() }
            }
        } finally { $shared.Dispose() }
    }
    return $selected
}

# Check class filters and *all* registered device instances, including unplugged devices.
# A driver software key holding EnumeratorClass must belong to the selected instance alone.
function Assert-NoOtherReference($Key, [int]$Depth, $Journal, [string]$Path = '') {
    if ($Depth -eq 0) {
        if ($Path -eq $Journal.Id) { return }
        foreach ($name in 'Service', 'UpperFilters', 'LowerFilters') {
            if ($Key.GetValue($name) -contains 'libusb0') { Refuse 'Another Windows device or class uses libusb0.' }
        }
        if ($Key.GetValue('Driver') -eq $Journal.Driver) { Refuse 'Another device uses the iPad driver software key.' }
        return
    }
    foreach ($name in $Key.GetSubKeyNames()) {
        $child = $Key.OpenSubKey($name)
        if (-not $child) { continue }
        $next = if ($Path) { "$Path\$name" } else { $name }
        try { Assert-NoOtherReference $child ($Depth - 1) $Journal $next } finally { $child.Dispose() }
    }
}

function Assert-ExclusiveUse($Journal) {
    foreach ($entry in @(@('Enum', 3), @('Control\Class', 1))) {
        $root = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey("$script:control\$($entry[0])")
        try { Assert-NoOtherReference $root $entry[1] $Journal } finally { $root.Dispose() }
    }
}

function Invoke-SystemTool([string]$Name, [string[]]$Arguments, [int[]]$Allowed = @(0)) {
    $info = [Diagnostics.ProcessStartInfo]::new()
    $info.FileName = [IO.Path]::Combine([Environment]::SystemDirectory, $Name)
    $info.UseShellExecute = $false
    $info.CreateNoWindow = $true
    $info.RedirectStandardOutput = $true
    $info.RedirectStandardError = $true
    foreach ($argument in $Arguments) { $info.ArgumentList.Add($argument) }
    $process = [Diagnostics.Process]::Start($info)
    try {
        # Native diagnostics can contain serial numbers. Only the tool and exit code reach the client.
        $stdout = $process.StandardOutput.ReadToEndAsync()
        $stderr = $process.StandardError.ReadToEndAsync()
        if (-not $process.WaitForExit(20000)) { $process.Kill(); Refuse "$Name timed out." }
        if ($process.ExitCode -notin $Allowed) { Refuse "$Name failed with Windows error $($process.ExitCode)." }
    } finally { $process.Dispose() }
}

function Restart-Selected($Journal, [switch]$AllowAbsent) {
    if ($AllowAbsent -and -not [ReimsIpad]::Present($Journal.Id)) { return }
    try { Invoke-SystemTool 'pnputil.exe' @('/restart-device', $Journal.Id) } catch {
        if ($AllowAbsent -and -not [ReimsIpad]::Present($Journal.Id)) { return }
        throw
    }
    $clock = [Diagnostics.Stopwatch]::StartNew()
    do {
        if ([ReimsIpad]::Started($Journal.Id)) { return }
        Start-Sleep -Milliseconds 250
    } while ($clock.Elapsed.TotalSeconds -lt 12)
    if ($AllowAbsent -and -not [ReimsIpad]::Present($Journal.Id)) { return }
    Refuse 'Windows did not restart the selected iPad.'
}

function Assert-FilterStack($Journal, $Expected, [switch]$AllowAbsent) {
    foreach ($name in 'UpperFilters', 'LowerFilters') {
        $actual = [ReimsIpad]::Filters($Journal.Id, ($name -eq 'UpperFilters'))
        if ($null -eq $actual) {
            if ($AllowAbsent -and -not [ReimsIpad]::Present($Journal.Id)) { return }
            Refuse 'The selected iPad disconnected during its Windows driver change.'
        }
        $wanted = [string[]]@($Expected[$name].Value | Where-Object { $null -ne $_ })
        if (-not (Test-SameValue @{ Kind = 'MultiString'; Value = $actual } @{ Kind = 'MultiString'; Value = $wanted })) {
            Refuse "The active Windows $name list differs from the requested iPad filters."
        }
    }
}

function Read-FilterService {
    $key = [Microsoft.Win32.Registry]::LocalMachine.OpenSubKey("$script:control\Services\libusb0")
    if (-not $key) { return }
    try { return @{ ImagePath = $key.GetValue('ImagePath'); Type = $key.GetValue('Type'); Start = $key.GetValue('Start') } }
    finally { $key.Dispose() }
}

function Get-ImagePath($Journal) {
    if ($Journal.Cookie -cnotmatch '\A[a-f0-9]{32}\z') { Refuse 'Invalid saved session identifier.' }
    return "System32\drivers\reims-ipad-$($Journal.Cookie).sys"
}

function Get-ImageFile($Journal) {
    return [IO.Path]::Combine([Environment]::GetFolderPath('Windows'), (Get-ImagePath $Journal))
}

function Read-DriverBytes([string]$Directory) {
    if ($Directory -notmatch '\A[A-Za-z]:[\\/]' -or $Directory.Substring(2).Contains(':')) { Refuse 'Use a local driver directory.' }
    $path = [IO.Path]::GetFullPath([IO.Path]::Combine($Directory, 'libusb0.sys'))
    $drive = [IO.DriveInfo]::new([IO.Path]::GetPathRoot($path))
    if ($drive.DriveType -notin 'Fixed', 'Removable') { Refuse 'Use an extracted driver on a local disk.' }
    for ($part = $path; $part; $part = [IO.Path]::GetDirectoryName($part)) {
        if (([IO.File]::GetAttributes($part) -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
            Refuse 'Extract the driver into a directory without symbolic links or junctions.'
        }
    }
    $file = [IO.File]::OpenRead($path)
    try {
        if ($file.Length -ne 99224) { Refuse 'Expected the amd64 libusb-win32 1.4.0.2 driver.' }
        $reader = [IO.BinaryReader]::new($file)
        try { $bytes = $reader.ReadBytes([int]$file.Length) } finally { $reader.Dispose() }
    } finally { $file.Dispose() }
    $sha = [Security.Cryptography.SHA256]::Create()
    try { $hash = [BitConverter]::ToString($sha.ComputeHash($bytes)).Replace('-', '') } finally { $sha.Dispose() }
    if ($hash -cne $script:driverSha256) { Refuse 'The supplied driver differs from the released amd64 libusb-win32 1.4.0.2 file.' }
    return ,$bytes
}

function Install-Filter($Journal, [byte[]]$Bytes) {
    $image = Get-ImageFile $Journal
    # CreateNew inside the protected drivers directory. The pinned bytes we verified are the bytes we write.
    $file = [IO.File]::Open($image, 'CreateNew', 'Write', 'None')
    try { $file.Write($Bytes, 0, $Bytes.Length); $file.Flush($true) } finally { $file.Dispose() }
    if ((Get-AuthenticodeSignature -LiteralPath $image).Status -ne 'Valid') { Refuse 'Windows could not validate the libusb-win32 driver signature.' }
    Invoke-SystemTool 'sc.exe' @('create', 'libusb0', 'type=', 'kernel', 'start=', 'demand', 'binPath=', (Get-ImagePath $Journal))
}

function Remove-FilterService {
    # 1062 is already stopped, 1072 is marked for deletion, and 1060 is already gone.
    Invoke-SystemTool 'sc.exe' @('stop', 'libusb0') @(0, 1062, 1072, 1060)
    Invoke-SystemTool 'sc.exe' @('delete', 'libusb0') @(0, 1072, 1060)
    $clock = [Diagnostics.Stopwatch]::StartNew()
    while (Read-FilterService) {
        if ($clock.Elapsed.TotalSeconds -ge 10) { Refuse 'Windows is still unloading libusb0. Retry recovery after it unloads.' }
        Start-Sleep -Milliseconds 250
    }
}

function Remove-SessionImage($Journal) {
    # Only the random, journal-owned image can be removed, including a partial copy after a crash.
    [IO.File]::Delete((Get-ImageFile $Journal))
}

function Remove-OwnedDriver($Journal) {
    $service = Read-FilterService
    if ($service) {
        if ($service.ImagePath -ne (Get-ImagePath $Journal) -or $service.Type -ne 1 -or $service.Start -ne 3) {
            Refuse 'The libusb0 service belongs to another installation. Its configuration was preserved.'
        }
        Assert-ExclusiveUse $Journal
        Remove-FilterService
    }
    Remove-SessionImage $Journal
}

function Open-JournalKey([switch]$Create) {
    $root = [Microsoft.Win32.Registry]::LocalMachine
    if ($Create) {
        $acl = [Security.AccessControl.RegistrySecurity]::new()
        $acl.SetSecurityDescriptorSddlForm('O:BAG:BAD:P(A;;KA;;;BA)(A;;KA;;;SY)')
        $key = $root.CreateSubKey($script:journalName, [Microsoft.Win32.RegistryKeyPermissionCheck]::ReadWriteSubTree, $acl)
    } else { $key = $root.OpenSubKey($script:journalName, $true) }
    if (-not $key) { return }
    $acl = $key.GetAccessControl()
    $trusted = @('S-1-5-32-544', 'S-1-5-18')
    $rules = @($acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]))
    if (-not $acl.AreAccessRulesProtected -or $acl.GetOwner([Security.Principal.SecurityIdentifier]).Value -notin $trusted -or
        @($rules | Where-Object { $_.IdentityReference.Value -notin $trusted }).Count) {
        $key.Dispose()
        Refuse 'Windows driver recovery storage has unexpected permissions.'
    }
    return $key
}

function Read-Journal {
    $key = Open-JournalKey
    if (-not $key) { return }
    try { $saved = $key.GetValue('Session') } finally { $key.Dispose() }
    if ($null -ne $saved) {
        $journal = [Management.Automation.PSSerializer]::Deserialize($saved)
        if ($journal.Version -ne 1 -or $journal.Stage -notin 'prepared', 'device', 'restored' -or
            $journal.Id -notmatch $script:idPattern -or $journal.Driver -notmatch $script:driverPattern -or
            $journal.Cookie -cnotmatch '\A[a-f0-9]{32}\z' -or $journal.Original.Count -ne $script:settings.Count) {
            Refuse 'The Windows driver recovery record has an unexpected format.'
        }
        foreach ($name in $script:settings) {
            if ($journal.Original[$name].Kind -notin 'Absent', 'Binary', 'None', 'DWord', 'QWord', 'String', 'ExpandString', 'MultiString') {
                Refuse 'The Windows driver recovery record contains an unknown value kind.'
            }
        }
        return $journal
    }
}

function Save-Journal($Journal) {
    $key = Open-JournalKey -Create
    try {
        # Preserve array types, unexpanded strings, and strings that resemble timestamps.
        $key.SetValue('Session', [Management.Automation.PSSerializer]::Serialize($Journal, 8), 'String')
        $key.Flush() # A single durable value before any associated operation.
    } finally { $key.Dispose() }
}

function Clear-Journal {
    $key = Open-JournalKey
    if ($key) {
        try { $key.DeleteValue('Session', $false); $key.Flush() } finally { $key.Dispose() }
    }
}

function New-Journal($Selected) {
    if ((Read-FilterService) -or [IO.File]::Exists([IO.Path]::Combine([Environment]::SystemDirectory, 'drivers\libusb0.sys'))) {
        Refuse 'This host already has libusb0 installed. Its existing driver was preserved.'
    }
    Assert-ExclusiveUse $Selected
    $journal = @{
        Version = 1; Cookie = [guid]::NewGuid().ToString('N'); Stage = 'prepared'
        Id = $Selected.Id; Driver = $Selected.Driver; Original = [ordered]@{}
    }
    if ([IO.File]::Exists((Get-ImageFile $journal))) { Refuse 'The temporary driver image already exists.' }
    foreach ($name in $script:settings) { $journal.Original[$name] = Read-DeviceValue $journal $name }
    if ($journal.Original.UpperFilters.Kind -notin 'Absent', 'MultiString' -or
        $journal.Original.UpperFilters.Value -contains 'libusb0' -or $journal.Original.LowerFilters.Kind -ne 'MultiString' -or
        $journal.Original.LowerFilters.Value -notcontains 'AppleLowerFilter' -or $journal.Original.LowerFilters.Value -contains 'libusb0') {
        Refuse 'The iPad has an unsupported Windows filter configuration.'
    }
    return $journal
}

function Restore-Transaction($Journal) {
    if ($Journal.Stage -eq 'device') {
        Assert-DeviceIdentity $Journal
        Assert-ExclusiveUse $Journal
        $probe = Get-SettingsPlan $Journal 'probe'
        $switched = Get-SettingsPlan $Journal 'switch'
        foreach ($name in $script:settings) {
            $actual = Read-DeviceValue $Journal $name
            if (Test-SameValue $actual $Journal.Original[$name]) { continue }
            if (-not (Test-SameValue $actual $probe[$name]) -and -not (Test-SameValue $actual $switched[$name])) {
                Refuse "The iPad $name value changed outside this session. The recovery record was kept."
            }
            Write-DeviceValue $Journal $name $Journal.Original[$name]
        }
        Restart-Selected $Journal -AllowAbsent
        foreach ($name in $script:settings) {
            if (-not (Test-SameValue (Read-DeviceValue $Journal $name) $Journal.Original[$name])) { Refuse "The iPad $name value was not restored." }
        }
        Assert-FilterStack $Journal $Journal.Original -AllowAbsent
        $Journal.Stage = 'restored'
        Save-Journal $Journal
    }
    Remove-OwnedDriver $Journal
    Clear-Journal
}

function Get-PublicMessage($ErrorRecord) {
    $cause = $ErrorRecord.Exception
    while ($cause) {
        if ($cause.GetType() -eq [System.ApplicationException]) { return $cause.Message }
        $cause = $cause.InnerException
    }
    # Built-in error messages can carry a serial number, local path or account name.
    return "Windows could not complete the driver operation ($($ErrorRecord.Exception.GetType().Name))."
}

function Invoke-DriverSession {
    $identity = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
    if (-not $identity.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) { Refuse 'Windows administrator approval is required.' }
    if ($PSVersionTable.PSEdition -ne 'Core' -or $PSVersionTable.PSVersion.Major -ne 7 -or
        [Runtime.InteropServices.RuntimeInformation]::OSArchitecture -ne 'X64' -or
        [Runtime.InteropServices.RuntimeInformation]::ProcessArchitecture -ne 'X64') { Refuse 'Use 64-bit PowerShell 7 on x64 Windows.' }
    $env:PSModulePath = [IO.Path]::Combine($PSHOME, 'Modules') + ';' + [IO.Path]::Combine([Environment]::SystemDirectory, 'WindowsPowerShell\v1.0\Modules')
    Set-Location -LiteralPath ([Environment]::SystemDirectory)
    Initialize-Native
    $owner = $null
    $pipe = $null
    $mutex = $null
    $locked = $false
    $trustedPeer = $false
    $recoveryPending = $false
    $journal = $null
    $result = 0
    try {
        if (-not $Recover) {
            $owner = [Diagnostics.Process]::GetProcessById($OwnerPid)
            $pipe = Open-SessionPipe $owner $Token
            $connected = $pipe.WaitForConnectionAsync()
            $clock = [Diagnostics.Stopwatch]::StartNew()
            while (-not $connected.Wait(250)) {
                if ($owner.HasExited -or $clock.Elapsed.TotalSeconds -ge 45) { Refuse 'The requesting USB helper did not connect.' }
            }
            $trustedPeer = [ReimsIpad]::IsClient($pipe, $OwnerPid) -and -not $owner.HasExited
            if (-not $trustedPeer) { Refuse 'The connected process is not the requesting USB helper.' }
        }
        $security = [Security.AccessControl.MutexSecurity]::new()
        $security.SetSecurityDescriptorSddlForm('D:P(A;;GA;;;BA)(A;;GA;;;SY)')
        $created = $false
        $mutex = [Threading.MutexAcl]::Create($false, 'Global\Reims.WindowsIpad.DriverSession', [ref]$created, $security)
        try { $locked = $mutex.WaitOne(0) } catch [Threading.AbandonedMutexException] { $locked = $true }
        if (-not $locked) { Refuse 'Another Windows iPad driver session is active.' }
        $recoveryPending = $true
        $stale = Read-Journal
        if ($stale) { Restore-Transaction $stale }
        $recoveryPending = $false
        if (-not $Recover) {
            $bytes = Read-DriverBytes $DriverDir
            $device = Get-SelectedDevice
            Send-Status $pipe 'selected' @{ instance_id = $device.Id; hub_instance = $device.Hub; hub_port = $device.Port }
            if ((Wait-Signal $pipe $owner 'B') -eq 'B') {
                $current = Get-SelectedDevice
                if ($current.Id -ne $device.Id -or $current.Driver -ne $device.Driver -or $current.Hub -ne $device.Hub -or $current.Port -ne $device.Port) {
                    Refuse 'The selected USB device changed during preparation.'
                }
                $prepared = New-Journal $device
                Save-Journal $prepared
                $journal = $prepared
                Install-Filter $journal $bytes
                $journal.Stage = 'device'
                Save-Journal $journal
                Set-SessionConfiguration $journal 'probe'
                Restart-Selected $journal
                Assert-FilterStack $journal (Get-SettingsPlan $journal 'probe')
                Send-Status $pipe 'probe'
                if ((Wait-Signal $pipe $owner 'P') -eq 'P') {
                    Assert-DeviceIdentity $journal
                    Set-SessionConfiguration $journal 'switch'
                    $arrival = [ReimsIpad]::Arrival($journal.Id)
                    Send-Status $pipe 'switch'
                    $null = Wait-Signal $pipe $owner 'R' $journal.Id $arrival
                }
            }
        }
    } catch {
        $result = 1
        $message = Get-PublicMessage $_
        if ($trustedPeer) { try { Send-Status $pipe 'error' @{ message = $message } } catch {} }
        else { [Console]::Error.WriteLine($message) }
    } finally {
        try {
            if ($journal) { Restore-Transaction $journal }
            if ($trustedPeer -and -not $recoveryPending) { try { Send-Status $pipe 'restored' } catch {} }
        } catch {
            $result = 1
            $message = 'iPad recovery is pending. Reconnect the same iPad and run -Recover. ' + (Get-PublicMessage $_)
            if ($trustedPeer) { try { Send-Status $pipe 'error' @{ message = $message } } catch {} }
            else { [Console]::Error.WriteLine($message) }
        } finally {
            if ($locked) { $mutex.ReleaseMutex() }
            if ($mutex) { $mutex.Dispose() }
            if ($pipe) { $pipe.Dispose() }
            if ($owner) { $owner.Dispose() }
        }
    }
    return $result
}

if ($MyInvocation.InvocationName -ne '.') {
    try { exit (Invoke-DriverSession) }
    catch { [Console]::Error.WriteLine((Get-PublicMessage $_)); exit 1 }
}
