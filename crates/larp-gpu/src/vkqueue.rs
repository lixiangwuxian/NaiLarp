//! How many queues the driver offers in the Vulkan queue family behind a
//! D3D12 queue, where the D3D12 device is vkd3d-proton's (Wine or Proton).
//!
//! vkd3d-proton gives its Vulkan instance, physical device and each D3D12
//! queue's queue family through `ID3D12DXVKInteropDevice`
//! (`include/vkd3d_device_vkd3d_ext.idl`); the family's properties come from
//! `vkGetPhysicalDeviceQueueFamilyProperties`, called through the Vulkan
//! module vkd3d-proton made the instance with. A native D3D12 driver has no
//! such interface, so there the count is not known.
//!
//! With the `single_queue` option in `VKD3D_CONFIG`, vkd3d-proton makes one
//! queue per family whatever the driver offers (`libs/vkd3d/device.c`,
//! `vkd3d_select_queues`), so the count in use is 1.

use std::ffi::c_void;

use windows::Win32::Graphics::Direct3D12::{ID3D12CommandQueue, ID3D12Device};
use windows::core::{GUID, HRESULT, Interface};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};

/// `ID3D12DXVKInteropDevice`.
const IID_DXVK_INTEROP_DEVICE: GUID = GUID::from_u128(0x39da4e09_bd1c_4198_9fae_86bbe3be41fd);

/// `ID3D12DXVKInteropDevice`'s methods up to `GetVulkanQueueInfo`, in the
/// IDL's order after `IUnknown`'s three.
#[repr(C)]
struct InteropVtbl {
    _query_interface: usize,
    _add_ref: usize,
    release: unsafe extern "system" fn(this: *mut c_void) -> u32,
    _get_dxgi_adapter: usize,
    _get_instance_extensions: usize,
    _get_device_extensions: usize,
    _get_device_features: usize,
    get_vulkan_handles: unsafe extern "system" fn(
        this: *mut c_void,
        instance: *mut *mut c_void,
        physical_device: *mut *mut c_void,
        device: *mut *mut c_void,
    ) -> HRESULT,
    get_vulkan_queue_info: unsafe extern "system" fn(
        this: *mut c_void,
        queue: *mut c_void,
        vk_queue: *mut *mut c_void,
        family: *mut u32,
    ) -> HRESULT,
}
/// Nine method pointers; `Release`, `GetVulkanHandles` and
/// `GetVulkanQueueInfo` are the third, eighth and ninth.
const _: () = assert!(size_of::<InteropVtbl>() == 9 * size_of::<*const c_void>());
const _: () = assert!(std::mem::offset_of!(InteropVtbl, release) == 2 * size_of::<*const c_void>());
const _: () = assert!(
    std::mem::offset_of!(InteropVtbl, get_vulkan_handles) == 7 * size_of::<*const c_void>()
);
const _: () = assert!(
    std::mem::offset_of!(InteropVtbl, get_vulkan_queue_info) == 8 * size_of::<*const c_void>()
);

/// `VkQueueFamilyProperties`: flags, queue count, timestamp bits and the
/// minimum image transfer granularity (a `VkExtent3D`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct QueueFamilyProperties {
    queue_flags: u32,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
}
const _: () = assert!(size_of::<QueueFamilyProperties>() == 24);
const _: () = assert!(std::mem::offset_of!(QueueFamilyProperties, queue_count) == 4);

type GetInstanceProcAddr =
    unsafe extern "system" fn(instance: *mut c_void, name: *const u8) -> *const c_void;
type GetQueueFamilyProperties = unsafe extern "system" fn(
    physical_device: *mut c_void,
    count: *mut u32,
    properties: *mut QueueFamilyProperties,
);

/// Vulkan API versions and driver-property identifiers used by the host gate.
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: u32 = 1_000_059_001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES: u32 = 1_000_196_000;
pub(crate) const DRIVER_ID_NVIDIA_PROPRIETARY: u32 = 4;
#[cfg(test)]
pub(crate) const DRIVER_ID_MESA_NVK: u32 = 24;

/// `VkPhysicalDeviceProperties2`; the properties payload is opaque here.
/// Vulkan writes the full core structure, but this module reads only its pNext.
#[repr(C)]
struct PhysicalDeviceProperties2 {
    s_type: u32,
    p_next: *mut c_void,
    _properties: [u64; 128],
}
const _: () = assert!(std::mem::offset_of!(PhysicalDeviceProperties2, p_next) == 8);
const _: () = assert!(std::mem::offset_of!(PhysicalDeviceProperties2, _properties) == 16);
const _: () = assert!(size_of::<PhysicalDeviceProperties2>() >= 1_040);

/// `VkPhysicalDeviceDriverProperties`.
#[repr(C)]
struct DriverProperties {
    s_type: u32,
    p_next: *mut c_void,
    driver_id: u32,
    _driver_name: [i8; 256],
    _driver_info: [i8; 256],
    _conformance_version: [u8; 4],
}
const _: () = assert!(size_of::<DriverProperties>() == 536);
const _: () = assert!(std::mem::offset_of!(DriverProperties, p_next) == 8);
const _: () = assert!(std::mem::offset_of!(DriverProperties, driver_id) == 16);
const _: () = assert!(std::mem::offset_of!(DriverProperties, _driver_name) == 20);
const _: () = assert!(std::mem::offset_of!(DriverProperties, _driver_info) == 276);
const _: () = assert!(std::mem::offset_of!(DriverProperties, _conformance_version) == 532);

/// `VkExtensionProperties`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ExtensionProperties {
    extension_name: [i8; 256],
    _spec_version: u32,
}
impl Default for ExtensionProperties {
    fn default() -> Self {
        Self {
            extension_name: [0; 256],
            _spec_version: 0,
        }
    }
}
const _: () = assert!(size_of::<ExtensionProperties>() == 260);
const _: () = assert!(std::mem::offset_of!(ExtensionProperties, _spec_version) == 256);

type GetPhysicalDeviceProperties =
    unsafe extern "system" fn(physical_device: *mut c_void, properties: *mut c_void);
type GetPhysicalDeviceProperties2 = unsafe extern "system" fn(
    physical_device: *mut c_void,
    properties: *mut PhysicalDeviceProperties2,
);
type EnumerateDeviceExtensionProperties = unsafe extern "system" fn(
    physical_device: *mut c_void,
    layer_name: *const i8,
    property_count: *mut u32,
    properties: *mut ExtensionProperties,
) -> i32;

pub(crate) const fn is_nvidia_proprietary_driver(driver_id: u32) -> bool {
    driver_id == DRIVER_ID_NVIDIA_PROPRIETARY
}

/// The interface, released when dropped.
struct Interop(*mut c_void);

impl Interop {
    fn vtbl(&self) -> &InteropVtbl {
        // SAFETY: a live COM interface: its first word points at its vtable,
        // which lives as long as the object.
        unsafe { &**(self.0 as *const *const InteropVtbl) }
    }
}

impl Drop for Interop {
    fn drop(&mut self) {
        // SAFETY: `Interop` owns the one reference `QueryInterface` gave.
        unsafe { (self.vtbl().release)(self.0) };
    }
}

/// vkd3d-proton's Vulkan handles, kept alive by the queried interop interface.
struct VulkanDevice {
    interop: Interop,
    instance: *mut c_void,
    physical_device: *mut c_void,
}

/// Gets the Vulkan instance and physical device behind a vkd3d-proton D3D12 device.
fn vulkan_device(device: &ID3D12Device) -> Result<VulkanDevice, String> {
    let mut raw = std::ptr::null_mut();
    // SAFETY: a live device; `raw` receives a referenced interface on success.
    unsafe { device.query(&IID_DXVK_INTEROP_DEVICE, &mut raw) }
        .ok()
        .map_err(|e| {
            format!("the D3D12 device is not vkd3d-proton's (no ID3D12DXVKInteropDevice: {e})")
        })?;
    let interop = Interop(raw);
    let (mut instance, mut physical_device, mut vk_device) = (
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
    );
    // SAFETY: a live interface and three out pointers that live through the call.
    unsafe {
        (interop.vtbl().get_vulkan_handles)(
            interop.0,
            &mut instance,
            &mut physical_device,
            &mut vk_device,
        )
    }
    .ok()
    .map_err(|e| format!("vkd3d-proton gave no Vulkan handles: {e}"))?;
    if instance.is_null() || physical_device.is_null() {
        return Err("vkd3d-proton gave a null Vulkan instance or physical device".to_owned());
    }
    Ok(VulkanDevice {
        interop,
        instance,
        physical_device,
    })
}

/// Where a graphics queue count comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CountFrom {
    /// The driver's `queueCount` for the queue family.
    Driver,
    /// vkd3d-proton's `single_queue` option, which makes one queue.
    SingleQueue,
}

impl CountFrom {
    /// The source as a log line names it.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Driver => "the Vulkan driver",
            Self::SingleQueue => "VKD3D_CONFIG single_queue",
        }
    }
}

/// How many Vulkan queues vkd3d-proton has in the family behind a D3D12
/// graphics queue, and where that count comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GraphicsQueues {
    pub(crate) count: u32,
    pub(crate) from: CountFrom,
}

/// The Vulkan queues vkd3d-proton has in the family it runs `queue` (one
/// of `device`'s): 1 under `single_queue` in `VKD3D_CONFIG`, read now
/// (vkd3d-proton read it when it made the first device), without asking the
/// driver; otherwise the driver's count. An error says why it is not known:
/// the device is not vkd3d-proton's (a native D3D12 driver), or a step of
/// the reading failed.
pub(crate) fn graphics_queues(
    device: &ID3D12Device,
    queue: &ID3D12CommandQueue,
) -> Result<GraphicsQueues, String> {
    let config = std::env::var("VKD3D_CONFIG").unwrap_or_default();
    queues_in_use(&config, || family_queue_count(device, queue))
}

/// The count in use from `VKD3D_CONFIG`'s text and, only when `single_queue`
/// is absent, the driver's count: a proxy that does not forward the interop
/// interface (Streamline's) leaves the driver count unknown, which
/// `single_queue` does not need.
fn queues_in_use(
    vkd3d_config: &str,
    driver: impl FnOnce() -> Result<u32, String>,
) -> Result<GraphicsQueues, String> {
    if has_option(vkd3d_config, "single_queue") {
        return Ok(GraphicsQueues {
            count: 1,
            from: CountFrom::SingleQueue,
        });
    }
    Ok(GraphicsQueues {
        count: driver()?,
        from: CountFrom::Driver,
    })
}

/// Whether `option` is one of `config`'s options, as vkd3d-proton matches
/// them (`vkd3d_debug_list_has_member`): the whole text between `,` or `;`
/// separators, spaces included.
fn has_option(config: &str, option: &str) -> bool {
    config.split([',', ';']).any(|o| o == option)
}

/// The number of queues the driver offers in the Vulkan queue family that
/// vkd3d-proton runs `queue` (one of `device`'s) on: its `queueCount`.
/// An error says why it is not known: the device is not vkd3d-proton's
/// (a native D3D12 driver), or a step of the reading failed.
fn family_queue_count(device: &ID3D12Device, queue: &ID3D12CommandQueue) -> Result<u32, String> {
    let vk = vulkan_device(device)?;
    let mut vk_queue = std::ptr::null_mut();
    let mut family = u32::MAX;
    // SAFETY: a live interface, a live queue of its device, and out pointers
    // that live through the call.
    unsafe {
        (vk.interop.vtbl().get_vulkan_queue_info)(
            vk.interop.0,
            queue.as_raw(),
            &mut vk_queue,
            &mut family,
        )
    }
    .ok()
    .map_err(|e| format!("vkd3d-proton gave no Vulkan queue family for the queue: {e}"))?;
    let get_proc = instance_proc_addr()?;
    // SAFETY: the instance vkd3d-proton made through this module, and a
    // terminated name.
    let properties = unsafe {
        get_proc(
            vk.instance,
            c"vkGetPhysicalDeviceQueueFamilyProperties".as_ptr().cast(),
        )
    };
    if properties.is_null() {
        return Err("Vulkan gave no vkGetPhysicalDeviceQueueFamilyProperties".to_owned());
    }
    // SAFETY: the function the Vulkan loader gave for that name.
    let properties =
        unsafe { std::mem::transmute::<*const c_void, GetQueueFamilyProperties>(properties) };
    let mut count = 0;
    // SAFETY: the instance's physical device; with no array the call only
    // writes the family count.
    unsafe { properties(vk.physical_device, &mut count, std::ptr::null_mut()) };
    let mut families = vec![QueueFamilyProperties::default(); count as usize];
    // SAFETY: `families` holds `count` entries, and the call writes at most `count`.
    unsafe { properties(vk.physical_device, &mut count, families.as_mut_ptr()) };
    families
        .get(family as usize)
        .map(|f| f.queue_count)
        .ok_or_else(|| format!("Vulkan has no queue family {family} ({count} families)"))
}
/// The Vulkan driver's registered Khronos ID for a vkd3d-proton device.
/// A native D3D12 device or a Vulkan driver exposing neither the extension
/// nor its Vulkan 1.2 core promotion has no readable ID; callers fail closed.
pub(crate) fn driver_id(device: &ID3D12Device) -> Result<u32, String> {
    let vk = vulkan_device(device)?;
    let get_proc = instance_proc_addr()?;
    if !driver_properties_supported(get_proc, vk.instance, vk.physical_device)? {
        return Err("Vulkan device does not expose driver properties".to_owned());
    }
    let get_properties =
        get_physical_device_properties2(get_proc, vk.instance, vk.physical_device)?;
    let mut driver = DriverProperties {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
        p_next: std::ptr::null_mut(),
        driver_id: 0,
        _driver_name: [0; 256],
        _driver_info: [0; 256],
        _conformance_version: [0; 4],
    };
    let mut properties = PhysicalDeviceProperties2 {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        p_next: (&mut driver as *mut DriverProperties).cast(),
        _properties: [0; 128],
    };
    // SAFETY: vkd3d-proton's live physical device; both output structs have
    // Vulkan's C layout and remain valid for the duration of the query.
    unsafe { get_properties(vk.physical_device, &mut properties) };
    Ok(driver.driver_id)
}

/// Whether driver properties are exposed by the device extension or Vulkan 1.2 core.
fn driver_properties_available(extension_supported: bool, api_version: u32) -> bool {
    let major = (api_version >> 22) & 0x7f;
    let minor = (api_version >> 12) & 0x3ff;
    extension_supported || (major, minor) >= (1, 2)
}

/// Checks the core API version first, then the extension on older Vulkan devices.
fn driver_properties_supported(
    get_proc: GetInstanceProcAddr,
    instance: *mut c_void,
    physical_device: *mut c_void,
) -> Result<bool, String> {
    let api_version = physical_device_api_version(get_proc, instance, physical_device)?;
    if driver_properties_available(false, api_version) {
        return Ok(true);
    }

    // SAFETY: the live instance and a terminated device-extension command name.
    let proc = unsafe {
        get_proc(
            instance,
            c"vkEnumerateDeviceExtensionProperties".as_ptr().cast(),
        )
    };
    if proc.is_null() {
        return Err("Vulkan gave no vkEnumerateDeviceExtensionProperties".to_owned());
    }
    // SAFETY: Vulkan returned this address for vkEnumerateDeviceExtensionProperties.
    let enumerate = unsafe {
        std::mem::transmute::<*const c_void, EnumerateDeviceExtensionProperties>(proc)
    };
    let mut count = 0;
    // SAFETY: the live physical device; null output asks for the extension count.
    let result = unsafe {
        enumerate(
            physical_device,
            std::ptr::null(),
            &mut count,
            std::ptr::null_mut(),
        )
    };
    if result != 0 {
        return Err(format!(
            "Vulkan could not enumerate device extensions (VkResult {result})"
        ));
    }
    if count > 4_096 {
        return Err(format!(
            "Vulkan reported an unreasonable device-extension count ({count})"
        ));
    }
    if count == 0 {
        return Ok(false);
    }
    let mut extensions = vec![ExtensionProperties::default(); count as usize];
    // SAFETY: the vector has count writable entries; Vulkan may write no more.
    let result = unsafe {
        enumerate(
            physical_device,
            std::ptr::null(),
            &mut count,
            extensions.as_mut_ptr(),
        )
    };
    if result != 0 {
        return Err(format!(
            "Vulkan could not read device extensions (VkResult {result})"
        ));
    }
    let extension_supported = extensions.iter().take(count as usize).any(|extension| {
        extension
            .extension_name
            .iter()
            .map(|&byte| byte as u8)
            .take_while(|&byte| byte != 0)
            .eq(b"VK_KHR_driver_properties".iter().copied())
    });
    Ok(driver_properties_available(extension_supported, api_version))
}

/// The physical device's API version, the first field of VkPhysicalDeviceProperties.
fn physical_device_api_version(
    get_proc: GetInstanceProcAddr,
    instance: *mut c_void,
    physical_device: *mut c_void,
) -> Result<u32, String> {
    // SAFETY: the live Vulkan instance and a terminated command name.
    let proc = unsafe {
        get_proc(
            instance,
            c"vkGetPhysicalDeviceProperties".as_ptr().cast(),
        )
    };
    if proc.is_null() {
        return Err("Vulkan gave no vkGetPhysicalDeviceProperties".to_owned());
    }
    // SAFETY: Vulkan returned this address for vkGetPhysicalDeviceProperties.
    let get_properties =
        unsafe { std::mem::transmute::<*const c_void, GetPhysicalDeviceProperties>(proc) };
    // VkPhysicalDeviceProperties is smaller than this aligned output buffer;
    // only its first u32 (apiVersion) is read.
    let mut properties = [0u64; 128];
    // SAFETY: the physical device is live and the buffer is large enough for
    // the complete VkPhysicalDeviceProperties output structure.
    unsafe { get_properties(physical_device, properties.as_mut_ptr().cast()) };
    Ok(properties[0] as u32)
}

/// Gets vkGetPhysicalDeviceProperties2 (KHR first, then core when supported).
fn get_physical_device_properties2(
    get_proc: GetInstanceProcAddr,
    instance: *mut c_void,
    physical_device: *mut c_void,
) -> Result<GetPhysicalDeviceProperties2, String> {
    // SAFETY: the live instance and a terminated KHR command name.
    let mut proc = unsafe {
        get_proc(
            instance,
            c"vkGetPhysicalDeviceProperties2KHR".as_ptr().cast(),
        )
    };
    if proc.is_null() {
        // SAFETY: the live instance and a terminated core command name.
        proc = unsafe {
            get_proc(
                instance,
                c"vkGetPhysicalDeviceProperties2".as_ptr().cast(),
            )
        };
        if proc.is_null() {
            return Err("Vulkan gave no vkGetPhysicalDeviceProperties2 command".to_owned());
        }
        let device_api = physical_device_api_version(get_proc, instance, physical_device)?;
        let major = (device_api >> 22) & 0x7f;
        let minor = (device_api >> 12) & 0x3ff;
        if (major, minor) < (1, 1) {
            return Err("Vulkan physical device is below 1.1 and has no KHR properties2".to_owned());
        }
    }
    // SAFETY: Vulkan returned this address for vkGetPhysicalDeviceProperties2[KHR].
    Ok(unsafe { std::mem::transmute::<*const c_void, GetPhysicalDeviceProperties2>(proc) })
}

/// `vkGetInstanceProcAddr` of the Vulkan module vkd3d-proton loaded: it
/// tries `winevulkan.dll`, then `vulkan-1.dll` (`libs/d3d12core/main.c`),
/// and its handles are that module's.
fn instance_proc_addr() -> Result<GetInstanceProcAddr, String> {
    for name in ["winevulkan.dll", "vulkan-1.dll"] {
        let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
        // SAFETY: a terminated name. No reference to the module is taken:
        // vkd3d-proton keeps it loaded while its device lives.
        let module = unsafe { GetModuleHandleW(wide.as_ptr()) };
        if module.is_null() {
            continue;
        }
        // SAFETY: a loaded module and a terminated name.
        let Some(proc) =
            (unsafe { GetProcAddress(module, c"vkGetInstanceProcAddr".as_ptr().cast()) })
        else {
            continue;
        };
        // SAFETY: `vkGetInstanceProcAddr` has this signature (Vulkan's
        // `PFN_vkGetInstanceProcAddr`).
        return Ok(unsafe {
            std::mem::transmute::<unsafe extern "system" fn() -> isize, GetInstanceProcAddr>(proc)
        });
    }
    Err("neither winevulkan.dll nor vulkan-1.dll is loaded with vkGetInstanceProcAddr".to_owned())
}

#[cfg(test)]
mod tests {
    use super::{
        CountFrom, DRIVER_ID_MESA_NVK, DRIVER_ID_NVIDIA_PROPRIETARY, GraphicsQueues,
        driver_properties_available, is_nvidia_proprietary_driver, queues_in_use,
    };

    #[test]
    fn driver_id_distinguishes_nvidia_proprietary_from_mesa_nvk() {
        assert!(is_nvidia_proprietary_driver(DRIVER_ID_NVIDIA_PROPRIETARY));
        assert!(!is_nvidia_proprietary_driver(DRIVER_ID_MESA_NVK));
        assert!(!is_nvidia_proprietary_driver(0));
    }

    #[test]
    fn driver_properties_are_available_from_extension_or_vulkan_12_core() {
        let api_10 = 1 << 22;
        let api_11 = (1 << 22) | (1 << 12);
        let api_12 = (1 << 22) | (2 << 12);
        let api_13 = (1 << 22) | (3 << 12);

        assert!(driver_properties_available(true, api_10));
        assert!(!driver_properties_available(false, api_10));
        assert!(driver_properties_available(true, api_11));
        assert!(!driver_properties_available(false, api_11));
        assert!(driver_properties_available(false, api_12));
        assert!(driver_properties_available(false, api_13));
    }

    const DRIVER_16: GraphicsQueues = GraphicsQueues {
        count: 16,
        from: CountFrom::Driver,
    };
    const SINGLE: GraphicsQueues = GraphicsQueues {
        count: 1,
        from: CountFrom::SingleQueue,
    };

    fn driver_16() -> Result<u32, String> {
        Ok(16)
    }

    fn driver_unavailable() -> Result<u32, String> {
        Err("no ID3D12DXVKInteropDevice".to_owned())
    }

    // vkd3d-proton's option list: names separated by `,` or `;`, each
    // matched whole (`vkd3d_debug_list_has_member`).
    #[test]
    fn single_queue_makes_the_count_one() {
        for config in [
            "single_queue",
            "fault,single_queue",
            "single_queue;breadcrumbs",
            "a,single_queue;b",
        ] {
            assert_eq!(
                queues_in_use(config, driver_16),
                Ok(SINGLE),
                "VKD3D_CONFIG={config:?}"
            );
        }
    }

    // Streamline's queue proxy may not forward the interop interface: the
    // driver's count is unknown, and `single_queue` still says 1.
    #[test]
    fn single_queue_needs_no_driver_count() {
        let asked = std::cell::Cell::new(false);
        let counted = queues_in_use("fault,single_queue", || {
            asked.set(true);
            driver_unavailable()
        });
        assert_eq!(counted, Ok(SINGLE));
        assert!(!asked.get(), "the driver was queried under single_queue");
    }

    #[test]
    fn other_options_keep_the_driver_count() {
        for config in [
            "",
            "fault",
            "single_queue_x",
            "no_single_queue",
            " single_queue",
            "single_queue ",
        ] {
            assert_eq!(
                queues_in_use(config, driver_16),
                Ok(DRIVER_16),
                "VKD3D_CONFIG={config:?}"
            );
        }
    }

    #[test]
    fn an_unknown_driver_count_stays_unknown_without_single_queue() {
        assert_eq!(
            queues_in_use("fault", driver_unavailable),
            Err("no ID3D12DXVKInteropDevice".to_owned())
        );
    }
}
