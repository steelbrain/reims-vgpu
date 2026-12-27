//! wlanapi.dll's functions as the radio calls them ([`Calls`]), and its notices. The DLL is
//! loaded as the first radio starts, since a Windows without Wi-Fi may not have it: Windows Server
//! has it with the Wireless LAN Service feature alone.

use std::ffi::{CStr, c_char, c_void};
use std::marker::PhantomData;
use std::mem::{MaybeUninit, offset_of, size_of};
use std::ops::Deref;
use std::ptr::{NonNull, null, null_mut};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use windows_sys::Win32::Foundation::{
    ERROR_MOD_NOT_FOUND, ERROR_NOT_ENOUGH_MEMORY, ERROR_PROC_NOT_FOUND, HANDLE,
};
use windows_sys::Win32::NetworkManagement::WiFi::{
    DOT11_BSS_TYPE, DOT11_SSID, L2_NOTIFICATION_DATA, WLAN_API_VERSION_2_0, WLAN_BSS_ENTRY,
    WLAN_BSS_LIST, WLAN_CONNECTION_ATTRIBUTES, WLAN_CONNECTION_MODE,
    WLAN_CONNECTION_NOTIFICATION_DATA, WLAN_CONNECTION_PARAMETERS, WLAN_INTERFACE_INFO,
    WLAN_INTERFACE_INFO_LIST, WLAN_INTF_OPCODE, WLAN_NOTIFICATION_CALLBACK,
    WLAN_NOTIFICATION_SOURCE_ACM, WLAN_NOTIFICATION_SOURCE_NONE, WLAN_NOTIFICATION_SOURCES,
    WLAN_OPCODE_VALUE_TYPE, WLAN_PROFILE_INFO, WLAN_PROFILE_INFO_LIST, WLAN_PROFILE_USER,
    WLAN_RAW_DATA, dot11_BSS_type_infrastructure, wlan_connection_mode_auto,
    wlan_connection_mode_profile, wlan_connection_mode_temporary_profile,
    wlan_interface_state_connected, wlan_intf_opcode_channel_number,
    wlan_intf_opcode_current_connection, wlan_intf_opcode_rssi,
    wlan_notification_acm_connection_attempt_fail, wlan_notification_acm_connection_complete,
    wlan_notification_acm_connection_start, wlan_notification_acm_disconnected,
    wlan_notification_acm_interface_arrival, wlan_notification_acm_interface_removal,
    wlan_notification_acm_scan_complete, wlan_notification_acm_scan_fail,
};
use windows_sys::core::{BOOL, GUID, PCWSTR, PWSTR};

use super::super::Secret;
use super::Tell;
use super::acts::{Acts, Runner, Task};
use super::calls::{
    Act, Adapter, Attempt, Calls, Code, Id, Link, Mode, NOT_CONNECTED, NOT_FOUND, Notice, Point,
    is_gone,
};
use super::profile::{profile_name_from_xml, xml_has_transition_mode};

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// `LOAD_LIBRARY_SEARCH_SYSTEM32`: a DLL of this name beside the program is never loaded in the
/// system's place. The Windows SDK's value (`libloaderapi.h`).
const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x800;

/// What each function keeps for later, and takes null for.
type Reserved = *const c_void;

/// The DLL's functions, with the types windows-sys declares them with.
macro_rules! functions {
    ($($field:ident $name:literal ($($type:ty),*) $(-> $result:ty)?;)*) => {
        struct Functions {
            $($field: unsafe extern "system" fn($($type),*) $(-> $result)?,)*
        }

        impl Functions {
            fn load() -> Result<Functions, Code> {
                let name: Vec<u16> = "wlanapi.dll\0".encode_utf16().collect();
                // SAFETY: the name ends with a NUL; the DLL is the system's own, and stays loaded.
                let module = unsafe {
                    LoadLibraryExW(name.as_ptr(), null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32)
                };
                if module.is_null() {
                    return Err(ERROR_MOD_NOT_FOUND);
                }
                let find = |name: &CStr| {
                    // SAFETY: a module that stays loaded, and a name that ends with a NUL.
                    let address = unsafe { GetProcAddress(module, name.as_ptr()) };
                    NonNull::new(address).ok_or(ERROR_PROC_NOT_FOUND)
                };
                Ok(Functions {
                    $($field: {
                        let address = find($name)?.as_ptr();
                        // SAFETY: the DLL's function of this name, which has this type.
                        unsafe {
                            std::mem::transmute::<
                                *mut c_void,
                                unsafe extern "system" fn($($type),*) $(-> $result)?,
                            >(address)
                        }
                    },)*
                })
            }
        }
    };
}

functions! {
    open_handle c"WlanOpenHandle" (u32, Reserved, *mut u32, *mut HANDLE) -> u32;
    close_handle c"WlanCloseHandle" (HANDLE, Reserved) -> u32;
    free_memory c"WlanFreeMemory" (*const c_void);
    register_notification c"WlanRegisterNotification" (
        HANDLE, WLAN_NOTIFICATION_SOURCES, BOOL, WLAN_NOTIFICATION_CALLBACK, *const c_void,
        Reserved, *mut u32
    ) -> u32;
    enum_interfaces c"WlanEnumInterfaces" (
        HANDLE, Reserved, *mut *mut WLAN_INTERFACE_INFO_LIST
    ) -> u32;
    scan c"WlanScan" (
        HANDLE, *const GUID, *const DOT11_SSID, *const WLAN_RAW_DATA, Reserved
    ) -> u32;
    get_network_bss_list c"WlanGetNetworkBssList" (
        HANDLE, *const GUID, *const DOT11_SSID, DOT11_BSS_TYPE, BOOL, Reserved,
        *mut *mut WLAN_BSS_LIST
    ) -> u32;
    query_interface c"WlanQueryInterface" (
        HANDLE, *const GUID, WLAN_INTF_OPCODE, Reserved, *mut u32, *mut *mut c_void,
        *mut WLAN_OPCODE_VALUE_TYPE
    ) -> u32;
    get_profile_list c"WlanGetProfileList" (
        HANDLE, *const GUID, Reserved, *mut *mut WLAN_PROFILE_INFO_LIST
    ) -> u32;
    get_profile c"WlanGetProfile" (
        HANDLE, *const GUID, PCWSTR, Reserved, *mut PWSTR, *mut u32, *mut u32
    ) -> u32;
    connect c"WlanConnect" (
        HANDLE, *const GUID, *const WLAN_CONNECTION_PARAMETERS, Reserved
    ) -> u32;
    set_profile c"WlanSetProfile" (
        HANDLE, *const GUID, u32, PCWSTR, PCWSTR, BOOL, Reserved, *mut u32
    ) -> u32;
    delete_profile c"WlanDeleteProfile" (
        HANDLE, *const GUID, PCWSTR, Reserved
    ) -> u32;
    save_temporary_profile c"WlanSaveTemporaryProfile" (
        HANDLE, *const GUID, PCWSTR, PCWSTR, u32, BOOL, Reserved
    ) -> u32;
    disconnect c"WlanDisconnect" (HANDLE, *const GUID, Reserved) -> u32;
}

fn functions() -> Result<&'static Functions, Code> {
    static FUNCTIONS: OnceLock<Result<Functions, Code>> = OnceLock::new();
    FUNCTIONS
        .get_or_init(Functions::load)
        .as_ref()
        .map_err(|code| *code)
}

fn done(code: u32) -> Result<(), Code> {
    match code {
        0 => Ok(()),
        code => Err(code),
    }
}

/// Memory the DLL gave, which goes back to it.
struct Given<T>(NonNull<T>, &'static Functions);

impl<T> Given<T> {
    /// What a function that answered well has given; none is as good as nothing found.
    fn new(given: *mut T, functions: &'static Functions) -> Result<Given<T>, Code> {
        NonNull::new(given)
            .map(|given| Given(given, functions))
            .ok_or(NOT_FOUND)
    }
}

impl<T> Drop for Given<T> {
    fn drop(&mut self) {
        // SAFETY: the DLL allocated it, and nothing refers to it any more.
        unsafe { (self.1.free_memory)(self.0.as_ptr().cast_const().cast()) };
    }
}

/// An open handle to the service, whose notices go to `tell`.
struct Service {
    acts: Acts,
    /// Profiles this service itself created via `WlanSetProfile` and has not yet kept or deleted.
    created: Arc<Mutex<Vec<(Id, String)>>>,
    functions: &'static Functions,
    handle: HANDLE,
    /// What the callback is called with: this one's own, from `Box::into_raw`.
    tell: *mut Tell,
    /// It stays on the thread it is opened on.
    here: PhantomData<*const ()>,
}

/// A handle to the service, for its caller to close.
fn open_handle(functions: &Functions) -> Result<HANDLE, Code> {
    let mut handle = null_mut();
    let mut version = 0;
    // SAFETY: the out-pointers are to live locals.
    done(unsafe {
        (functions.open_handle)(WLAN_API_VERSION_2_0, null(), &mut version, &mut handle)
    })?;
    Ok(handle)
}

/// Opens the service.
pub(super) fn open(tell: &Tell) -> Result<Box<dyn Calls>, Code> {
    let functions = functions()?;
    let created: Arc<Mutex<Vec<(Id, String)>>> = Arc::default();
    let worker_created = Arc::clone(&created);
    let acts = Acts::start(
        move || WlanRunner::new(functions, worker_created),
        tell.clone(),
    )
    .map_err(|_| ERROR_NOT_ENOUGH_MEMORY)?;
    let handle = open_handle(functions)?;
    // From here on its drop closes the handle.
    let service = Service {
        acts,
        created,
        functions,
        handle,
        tell: Box::into_raw(Box::new(tell.clone())),
        here: PhantomData,
    };
    // Not the MSM's notices, which say more of a connection: a process that Windows' location setting
    // keeps from networks is refused those, and with them all (**measured**, on Windows 11).
    // SAFETY: an open handle, and a context that lives until the handle is closed.
    done(unsafe {
        (functions.register_notification)(
            handle,
            WLAN_NOTIFICATION_SOURCE_ACM,
            0,
            Some(told),
            service.tell.cast_const().cast(),
            null(),
            null_mut(),
        )
    })?;
    Ok(Box::new(service))
}

impl Drop for Service {
    fn drop(&mut self) {
        // SAFETY: the handle is open and not used again. To take the callback back waits for one
        // that runs, which takes no lock; closing the handle takes it back too, where the service
        // is gone. So nothing has the context any more as it is freed.
        unsafe {
            (self.functions.register_notification)(
                self.handle,
                WLAN_NOTIFICATION_SOURCE_NONE,
                0,
                None,
                null(),
                null(),
                null_mut(),
            );
            (self.functions.close_handle)(self.handle, null());
            drop(Box::from_raw(self.tell));
        }
    }
}

/// A handle for the calls that may wait: the thread that makes them has its own.
struct Own(HANDLE, &'static Functions);

impl Drop for Own {
    fn drop(&mut self) {
        // SAFETY: an open handle, not used again.
        unsafe { (self.1.close_handle)(self.0, null()) };
    }
}

/// What makes those calls, by a handle that is opened with the first, and anew once the service was
/// gone. Serializes `WlanSetProfile` and `WlanDeleteProfile` on the worker thread so an aborted
/// join can never race ahead of profile creation or delete a profile this service did not create.
struct WlanRunner {
    functions: &'static Functions,
    own: Option<Own>,
    created: Arc<Mutex<Vec<(Id, String)>>>,
}

impl WlanRunner {
    fn new(functions: &'static Functions, created: Arc<Mutex<Vec<(Id, String)>>>) -> Self {
        Self {
            functions,
            own: None,
            created,
        }
    }

    fn handle(&mut self) -> Result<HANDLE, Code> {
        match &self.own {
            Some(own) => Ok(own.0),
            None => Ok(self
                .own
                .insert(Own(open_handle(self.functions)?, self.functions))
                .0),
        }
    }

    fn delete_created(&mut self, radio: Id, profile: &str) {
        let was_ours = {
            let mut created = self.created.lock();
            if let Some(pos) = created
                .iter()
                .position(|(r, p)| *r == radio && p == profile)
            {
                created.swap_remove(pos);
                true
            } else {
                false
            }
        };
        if !was_ours {
            return;
        }
        let Ok(handle) = self.handle() else {
            return;
        };
        let name = wide(profile);
        // SAFETY: an open handle and a NUL-terminated profile name.
        let rc =
            unsafe { (self.functions.delete_profile)(handle, &guid(radio), name.as_ptr(), null()) };
        if is_gone(rc) {
            self.own = None;
        }
    }
}

impl Runner for WlanRunner {
    fn act(&mut self, radio: Id, act: &Act) -> Result<(), Code> {
        let handle = self.handle()?;
        let result = carry_out(self.functions, handle, radio, act, &self.created);
        if result.is_err_and(is_gone) {
            self.own = None;
        }
        result
    }

    fn forget(&mut self, radio: Id, profile: &str) {
        self.delete_created(radio, profile);
    }

    fn cleanup(&mut self) {
        let leftover = std::mem::take(&mut *self.created.lock());
        if leftover.is_empty() {
            return;
        }
        let Ok(handle) = self.handle() else {
            return;
        };
        for (radio, profile) in leftover {
            let name = wide(&profile);
            // SAFETY: an open handle and a NUL-terminated profile name.
            let rc = unsafe {
                (self.functions.delete_profile)(handle, &guid(radio), name.as_ptr(), null())
            };
            if is_gone(rc) {
                self.own = None;
                break;
            }
        }
    }
}

/// Has Windows do `act`.
fn carry_out(
    functions: &Functions,
    handle: HANDLE,
    radio: Id,
    act: &Act,
    created: &Mutex<Vec<(Id, String)>>,
) -> Result<(), Code> {
    let connect = |mode: WLAN_CONNECTION_MODE, profile: PCWSTR| {
        let parameters = WLAN_CONNECTION_PARAMETERS {
            wlanConnectionMode: mode,
            strProfile: profile,
            pDot11Ssid: null_mut(),
            pDesiredBssidList: null_mut(),
            dot11BssType: dot11_BSS_type_infrastructure,
            dwFlags: 0,
        };
        // SAFETY: an open handle; the parameters and the profile's text live over the call.
        done(unsafe { (functions.connect)(handle, &guid(radio), &parameters, null()) })
    };
    let set_and_connect = |wide_xml: &Wide, profile_name: &str| -> Result<(), Code> {
        let mut reason = 0u32;
        // SAFETY: an open handle; `wide_xml` is NUL-terminated and live over the call.
        // `bOverwrite = 0` prevents ever clobbering an existing Windows user profile.
        let set_rc = unsafe {
            (functions.set_profile)(
                handle,
                &guid(radio),
                WLAN_PROFILE_USER,
                wide_xml.as_ptr(),
                null(),
                0,
                null(),
                &mut reason,
            )
        };
        if set_rc != 0 {
            log::info!(
                target: "reims_vgpu::station",
                "station: WlanSetProfile returned err={set_rc} reason=0x{reason:x}"
            );
            return Err(set_rc);
        }
        {
            let mut list = created.lock();
            if !list.iter().any(|(r, p)| *r == radio && p == profile_name) {
                list.push((radio, profile_name.to_owned()));
            }
        }
        log::info!(
            target: "reims_vgpu::station",
            "station: connecting via WlanSetProfile user profile"
        );
        let name_wide = wide(profile_name);
        let res = connect(wlan_connection_mode_profile, name_wide.as_ptr());
        if res.is_err() {
            // Immediately remove the profile we just created so a rejected connect never leaks it.
            let mut list = created.lock();
            if let Some(pos) = list
                .iter()
                .position(|(r, p)| *r == radio && p == profile_name)
            {
                list.swap_remove(pos);
            }
            drop(list);
            // SAFETY: an open handle and a NUL-terminated profile name.
            unsafe {
                (functions.delete_profile)(handle, &guid(radio), name_wide.as_ptr(), null());
            }
        }
        res
    };
    match act {
        Act::By(profile) => connect(wlan_connection_mode_profile, wide(profile).as_ptr()),
        Act::ByNew(xml) => {
            let wide_xml = Wide::new(xml);
            let needs_user_profile = xml_has_transition_mode(xml.bytes());
            if needs_user_profile {
                if let Some(profile_name) = profile_name_from_xml(xml.bytes())
                    && let Ok(()) = set_and_connect(&wide_xml, &profile_name)
                {
                    return Ok(());
                }
                return connect(wlan_connection_mode_temporary_profile, wide_xml.as_ptr());
            }
            // Prefer temporary profiles so failed joins never mutate Windows' profile store;
            // only fall back to `WlanSetProfile(bOverwrite=0)` if Windows rejects the temp XML.
            match connect(wlan_connection_mode_temporary_profile, wide_xml.as_ptr()) {
                Ok(()) => Ok(()),
                Err(temp_err) => {
                    if !is_gone(temp_err)
                        && let Some(profile_name) = profile_name_from_xml(xml.bytes())
                        && let Ok(()) = set_and_connect(&wide_xml, &profile_name)
                    {
                        return Ok(());
                    }
                    Err(temp_err)
                }
            }
        }
        // SAFETY: an open handle.
        Act::End => done(unsafe { (functions.disconnect)(handle, &guid(radio), null()) }),
    }
}

/// The interface `radio` as Windows names it.
fn guid(radio: Id) -> GUID {
    GUID::from_u128(radio)
}

/// The interface Windows names `guid`.
fn id(guid: &GUID) -> Id {
    let last = u64::from_be_bytes(guid.data4);
    u128::from(guid.data1) << 96
        | u128::from(guid.data2) << 80
        | u128::from(guid.data3) << 64
        | u128::from(last)
}

fn ssid(name: &[u8]) -> DOT11_SSID {
    let mut ssid = DOT11_SSID {
        uSSIDLength: 0,
        ucSSID: [0; 32],
    };
    for (to, from) in ssid.ucSSID.iter_mut().zip(name) {
        *to = *from;
        ssid.uSSIDLength += 1;
    }
    ssid
}

fn name(ssid: &DOT11_SSID) -> Vec<u8> {
    let length = ssid.ucSSID.len().min(ssid.uSSIDLength as usize);
    ssid.ucSSID[..length].to_vec()
}

/// Text in a field of a fixed size, up to its NUL.
fn text(field: &[u16]) -> String {
    let end = field.iter().position(|unit| *unit == 0);
    String::from_utf16_lossy(&field[..end.unwrap_or(field.len())])
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain([0]).collect()
}

fn mode(mode: WLAN_CONNECTION_MODE) -> Mode {
    #[allow(
        non_upper_case_globals,
        reason = "the constants have Windows' own names"
    )]
    match mode {
        wlan_connection_mode_profile => Mode::Saved,
        wlan_connection_mode_temporary_profile => Mode::Given,
        wlan_connection_mode_auto => Mode::Auto,
        _ => Mode::Other,
    }
}

/// Copies the items of a list that the DLL gave: `count` of them from `first` on.
///
/// # Safety
/// `first` is the first of `count` items one after another.
unsafe fn items<T: Copy>(first: *const T, count: u32) -> Vec<T> {
    // SAFETY: the caller's.
    (0..count as usize)
        .map(|n| unsafe { first.add(n).read() })
        .collect()
}

/// The access point of an entry; None for a network without access points.
///
/// # Safety
/// `entry` is one of a list's entries, and its elements lie in the list too, where it says.
unsafe fn point(entry: *const WLAN_BSS_ENTRY) -> Option<Point> {
    // Each field is read by itself: the entry has a byte that is a bool, which Rust lets have two
    // values alone.
    // SAFETY: the caller's: a live entry, which Windows filled.
    unsafe {
        if (&raw const (*entry).dot11BssType).read() != dot11_BSS_type_infrastructure {
            return None;
        }
        const PRIVACY: u16 = 0x10;
        let elements = entry
            .cast::<u8>()
            .add((&raw const (*entry).ulIeOffset).read() as usize);
        let length = (&raw const (*entry).ulIeSize).read() as usize;
        Some(Point {
            name: name(&(&raw const (*entry).dot11Ssid).read()),
            bssid: (&raw const (*entry).dot11Bssid).read(),
            signal: (&raw const (*entry).lRssi).read(),
            beacon: (&raw const (*entry).usBeaconPeriod).read(),
            privacy: (&raw const (*entry).usCapabilityInformation).read() & PRIVACY != 0,
            khz: (&raw const (*entry).ulChCenterFrequency).read(),
            elements: std::slice::from_raw_parts(elements, length).to_vec(),
        })
    }
}

impl Service {
    /// One of the values Windows has of an interface.
    fn query<T: Copy>(&self, radio: Id, opcode: WLAN_INTF_OPCODE) -> Result<T, Code> {
        let (mut size, mut data) = (0, null_mut());
        // SAFETY: an open handle; the out-pointers are to live locals, and the one for the value's
        // kind may be null.
        done(unsafe {
            (self.functions.query_interface)(
                self.handle,
                &guid(radio),
                opcode,
                null(),
                &mut size,
                &mut data,
                null_mut(),
            )
        })?;
        let data = Given::new(data, self.functions)?;
        if (size as usize) < size_of::<T>() {
            return Err(NOT_FOUND);
        }
        // SAFETY: the DLL's own memory, of as many bytes at least; the types asked for are plain.
        Ok(unsafe { data.0.cast::<T>().as_ptr().read_unaligned() })
    }
}

impl Calls for Service {
    fn adapters(&mut self) -> Result<Vec<Adapter>, Code> {
        let mut list = null_mut();
        // SAFETY: an open handle, and a live out-pointer.
        done(unsafe { (self.functions.enum_interfaces)(self.handle, null(), &mut list) })?;
        let list = Given::new(list, self.functions)?;
        // SAFETY: a list the DLL gave, with as many interfaces as it says.
        let infos: Vec<WLAN_INTERFACE_INFO> = unsafe {
            let list = list.0.as_ptr().cast_const();
            let first = (&raw const (*list).InterfaceInfo).cast();
            items(first, (*list).dwNumberOfItems)
        };
        let adapter = |info: &WLAN_INTERFACE_INFO| Adapter {
            id: id(&info.InterfaceGuid),
            connected: info.isState == wlan_interface_state_connected,
        };
        Ok(infos.iter().map(adapter).collect())
    }

    fn scan(&mut self, radio: Id, name: Option<&[u8]>) -> Result<(), Code> {
        let name = name.map(ssid);
        let name = name.as_ref().map_or(null(), std::ptr::from_ref);
        // SAFETY: an open handle; the name is null or lives over the call.
        done(unsafe { (self.functions.scan)(self.handle, &guid(radio), name, null(), null()) })
    }

    fn points(&mut self, radio: Id) -> Result<Vec<Point>, Code> {
        let mut list = null_mut();
        // SAFETY: an open handle, and a live out-pointer; no name asks for every network, of
        // whichever security.
        done(unsafe {
            (self.functions.get_network_bss_list)(
                self.handle,
                &guid(radio),
                null(),
                dot11_BSS_type_infrastructure,
                0,
                null(),
                &mut list,
            )
        })?;
        let list = Given::new(list, self.functions)?;
        // SAFETY: a list the DLL gave, with as many entries as it says and their elements.
        Ok(unsafe {
            let list = list.0.as_ptr().cast_const();
            let first: *const WLAN_BSS_ENTRY = (&raw const (*list).wlanBssEntries).cast();
            (0..(*list).dwNumberOfItems as usize)
                .filter_map(|n| point(first.add(n)))
                .collect()
        })
    }

    fn link(&mut self, radio: Id) -> Result<Link, Code> {
        let on: WLAN_CONNECTION_ATTRIBUTES =
            self.query(radio, wlan_intf_opcode_current_connection)?;
        let link = &on.wlanAssociationAttributes;
        Ok(Link {
            mode: mode(on.wlanConnectionMode),
            profile: text(&on.strProfileName),
            name: name(&link.dot11Ssid),
            bssid: link.dot11Bssid,
            phy: link.dot11PhyType,
            auth: on.wlanSecurityAttributes.dot11AuthAlgorithm,
            signal: link.wlanSignalQuality,
            receive_kbps: link.ulRxRate,
            transmit_kbps: link.ulTxRate,
        })
    }

    fn signal(&mut self, radio: Id) -> Result<i32, Code> {
        self.query(radio, wlan_intf_opcode_rssi)
    }

    fn channel(&mut self, radio: Id) -> Result<u32, Code> {
        self.query(radio, wlan_intf_opcode_channel_number)
    }

    fn profiles(&mut self, radio: Id) -> Result<Vec<String>, Code> {
        let mut list = null_mut();
        // SAFETY: an open handle, and a live out-pointer.
        done(unsafe {
            (self.functions.get_profile_list)(self.handle, &guid(radio), null(), &mut list)
        })?;
        let list = Given::new(list, self.functions)?;
        // SAFETY: a list the DLL gave, with as many profiles as it says.
        let infos: Vec<WLAN_PROFILE_INFO> = unsafe {
            let list = list.0.as_ptr().cast_const();
            let first = (&raw const (*list).ProfileInfo).cast();
            items(first, (*list).dwNumberOfItems)
        };
        Ok(infos
            .iter()
            .map(|info| text(&info.strProfileName))
            .collect())
    }

    fn profile(&mut self, radio: Id, profile: &str) -> Result<String, Code> {
        let name = wide(profile);
        // Without WLAN_PROFILE_GET_PLAINTEXT_KEY its key stays encrypted.
        let mut flags = 0;
        let mut xml = null_mut();
        // SAFETY: an open handle, a name that ends with a NUL, and live out-pointers, of which the
        // one for the access may be null.
        done(unsafe {
            (self.functions.get_profile)(
                self.handle,
                &guid(radio),
                name.as_ptr(),
                null(),
                &mut xml,
                &mut flags,
                null_mut(),
            )
        })?;
        let xml = Given::new(xml, self.functions)?;
        let first = xml.0.as_ptr().cast_const();
        let mut units = Vec::new();
        // SAFETY: text the DLL gave, which ends with a NUL.
        unsafe {
            while first.add(units.len()).read() != 0 {
                units.push(first.add(units.len()).read());
            }
        }
        Ok(String::from_utf16_lossy(&units))
    }

    fn act(&mut self, radio: Id, act: Act, number: u32) {
        self.acts.put(Task { radio, act, number });
    }

    fn keep(&mut self, radio: Id, profile: &str) -> Result<(), Code> {
        {
            let mut created = self.created.lock();
            if let Some(pos) = created
                .iter()
                .position(|(r, p)| *r == radio && p == profile)
            {
                // Already persisted via `WlanSetProfile`; mark kept so worker cleanup keeps it.
                created.swap_remove(pos);
                return Ok(());
            }
        }
        let name = wide(profile);
        // SAFETY: an open handle, a name that ends with a NUL, and no security descriptor, which is
        // Windows' own then. A profile that has the name is not written over.
        let rc = unsafe {
            (self.functions.save_temporary_profile)(
                self.handle,
                &guid(radio),
                name.as_ptr(),
                null(),
                WLAN_PROFILE_USER,
                0,
                null(),
            )
        };
        // Tolerate `ERROR_NOT_FOUND` (1168), `ERROR_ALREADY_EXISTS` (183), and
        // `ERROR_INVALID_STATE` (5023) if Windows already promoted/persisted the profile.
        if rc == 0 || rc == NOT_FOUND || rc == 183 || rc == NOT_CONNECTED {
            Ok(())
        } else {
            Err(rc)
        }
    }

    fn forget(&mut self, radio: Id, profile: &str) -> Result<(), Code> {
        // Serialized through `Acts` so deletion always runs strictly after any in-flight
        // `WlanSetProfile` and only deletes profiles created by this service.
        self.acts.forget(radio, profile);
        Ok(())
    }
}

/// UTF-16 text with a key in it, that ends with a NUL, cleared as it is dropped.
struct Wide(Vec<u16>);

impl Wide {
    fn new(text: &Secret) -> Wide {
        // As many units as bytes at most, so that the text is not moved as it grows.
        let mut units = Vec::with_capacity(text.bytes().len() + 1);
        units.extend(
            std::str::from_utf8(text.bytes())
                .unwrap_or_default()
                .encode_utf16(),
        );
        units.push(0);
        Wide(units)
    }
}

impl Deref for Wide {
    type Target = [u16];

    fn deref(&self) -> &[u16] {
        &self.0
    }
}

impl Drop for Wide {
    fn drop(&mut self) {
        for unit in &mut self.0 {
            // SAFETY: a live, exclusive reference; the write is volatile so that it is made though
            // nothing reads the memory again.
            unsafe { std::ptr::write_volatile(unit, 0) };
        }
    }
}

/// Windows' callback, on a thread of its own: hands the notice on and returns.
///
/// # Safety
/// `data` is null or a notice of Windows', and `tell` the context the callback was registered with.
unsafe extern "system" fn told(data: *mut L2_NOTIFICATION_DATA, tell: *mut c_void) {
    // SAFETY: the caller's; the context lives until the callback is taken back.
    let (Some(data), Some(tell)) = (unsafe { data.as_ref() }, unsafe {
        tell.cast::<Tell>().as_ref()
    }) else {
        return;
    };
    // SAFETY: the notice's own data, of as many bytes as it says.
    let notice = (data.NotificationSource == WLAN_NOTIFICATION_SOURCE_ACM)
        .then(|| unsafe { notice(data) })
        .flatten();
    if let Some(notice) = notice {
        tell(id(&data.InterfaceGuid), notice);
    }
}

/// What an ACM notice says; None for one the radio has no use for.
///
/// # Safety
/// `pData` has `dwDataSize` readable bytes.
unsafe fn notice(data: &L2_NOTIFICATION_DATA) -> Option<Notice> {
    // SAFETY: the caller's.
    let attempt = || unsafe { attempt(data) };
    #[allow(
        non_upper_case_globals,
        reason = "the constants have Windows' own names"
    )]
    Some(match i32::try_from(data.NotificationCode).ok()? {
        wlan_notification_acm_scan_complete => Notice::Scanned,
        // SAFETY: the caller's.
        wlan_notification_acm_scan_fail => Notice::ScanFailed(unsafe { reason(data) }),
        wlan_notification_acm_connection_start => Notice::Started(attempt()?),
        wlan_notification_acm_connection_attempt_fail => Notice::TryFailed(attempt()?),
        wlan_notification_acm_connection_complete => Notice::Completed(attempt()?),
        wlan_notification_acm_disconnected => Notice::Disconnected(attempt()?),
        wlan_notification_acm_interface_arrival => Notice::Came,
        wlan_notification_acm_interface_removal => Notice::Went,
        _ => return None,
    })
}

/// Why a scan failed, by the reason in its notice, 0 where there is none.
///
/// # Safety
/// As [`notice`]'s.
unsafe fn reason(data: &L2_NOTIFICATION_DATA) -> u32 {
    if data.pData.is_null() || (data.dwDataSize as usize) < size_of::<u32>() {
        return 0;
    }
    // SAFETY: the caller's, and it is as long.
    unsafe { data.pData.cast_const().cast::<u32>().read_unaligned() }
}

/// The connection a notice is about.
///
/// # Safety
/// As [`notice`]'s.
unsafe fn attempt(data: &L2_NOTIFICATION_DATA) -> Option<Attempt> {
    // Up to the profile's XML, whose length varies.
    const FIXED: usize = offset_of!(WLAN_CONNECTION_NOTIFICATION_DATA, strProfileXml);
    if data.pData.is_null() || (data.dwDataSize as usize) < FIXED {
        return None;
    }
    let mut copy = MaybeUninit::<WLAN_CONNECTION_NOTIFICATION_DATA>::zeroed();
    // SAFETY: both have as many bytes, and every value is one of the type's, which is plain
    // integers.
    let attempt = unsafe {
        let to = copy.as_mut_ptr().cast::<u8>();
        std::ptr::copy_nonoverlapping(data.pData.cast_const().cast::<u8>(), to, FIXED);
        copy.assume_init()
    };
    Some(Attempt {
        mode: mode(attempt.wlanConnectionMode),
        profile: text(&attempt.strProfileName),
        name: name(&attempt.dot11Ssid),
        reason: attempt.wlanReasonCode,
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use parking_lot::Mutex;

    use super::*;

    #[test]
    fn a_radio_by_its_guid() {
        let radio = 0x0011_2233_4455_6677_8899_aabb_ccdd_eeff;
        assert_eq!(id(&guid(radio)), radio);
        assert_eq!(guid(radio).data4[0], 0x88);
    }

    #[test]
    fn a_name_in_its_field() {
        assert_eq!(name(&ssid(b"Loft")), b"Loft");
        assert_eq!(name(&ssid(&[7; 40])), [7; 32]);
        let mut wrong = ssid(b"Loft");
        wrong.uSSIDLength = u32::MAX;
        assert_eq!(name(&wrong).len(), 32);
        assert_eq!(text(&[0x41, 0xe4, 0, 0x42]), "A\u{e4}");
        assert_eq!(text(&[0x41; 3]), "AAA");
    }

    /// The callback reads a notice as Windows lays it out, and no more of it than there is
    #[test]
    fn a_notice() {
        let heard: Arc<Mutex<Vec<(Id, Notice)>>> = Arc::default();
        let keeps = heard.clone();
        let tell: Tell = Arc::new(move |radio, notice| keeps.lock().push((radio, notice)));
        let tell = (&raw const tell).cast_mut().cast();
        // SAFETY: all of it is integers, for which zero is a value.
        let mut about: WLAN_CONNECTION_NOTIFICATION_DATA = unsafe { std::mem::zeroed() };
        about.wlanConnectionMode = wlan_connection_mode_temporary_profile;
        about.strProfileName[0] = 0x4c;
        about.dot11Ssid = ssid(b"Loft");
        about.wlanReasonCode = 0x3_8006;
        let mut reason = 0x1_0002u32;
        let mut data = L2_NOTIFICATION_DATA {
            NotificationSource: WLAN_NOTIFICATION_SOURCE_ACM,
            NotificationCode: wlan_notification_acm_connection_complete as u32,
            InterfaceGuid: guid(9),
            dwDataSize: size_of::<WLAN_CONNECTION_NOTIFICATION_DATA>() as u32,
            pData: (&raw mut about).cast(),
        };
        // SAFETY: a notice whose data live, and this test's own context.
        unsafe {
            told(&mut data, tell);
            // One that is cut short says nothing, and one without data needs none.
            data.dwDataSize = 100;
            told(&mut data, tell);
            data.pData = null_mut();
            data.NotificationCode = wlan_notification_acm_scan_complete as u32;
            told(&mut data, tell);
            data.NotificationCode = wlan_notification_acm_scan_fail as u32;
            told(&mut data, tell);
            data.pData = (&raw mut reason).cast();
            data.dwDataSize = size_of::<u32>() as u32;
            told(&mut data, tell);
            data.NotificationSource = WLAN_NOTIFICATION_SOURCE_NONE;
            told(&mut data, tell);
            told(null_mut(), tell);
        }
        let heard = std::mem::take(&mut *heard.lock());
        let [
            (9, Notice::Completed(attempt)),
            (9, Notice::Scanned),
            (9, Notice::ScanFailed(0)),
            (9, Notice::ScanFailed(0x1_0002)),
        ] = &heard[..]
        else {
            panic!("{} notices", heard.len());
        };
        assert!(attempt.mode == Mode::Given && attempt.reason == 0x3_8006);
        assert_eq!(
            (&attempt.profile[..], &attempt.name[..]),
            ("L", &b"Loft"[..])
        );
    }

    #[test]
    fn text_with_a_key_is_not_moved() {
        let wide = Wide::new(&Secret::new("k\u{e4}y".as_bytes()));
        assert_eq!(&wide[..], [0x6b, 0xe4, 0x79, 0]);
        assert_eq!(wide.0.capacity(), 5);
    }
}
