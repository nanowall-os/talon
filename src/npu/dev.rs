// SPDX-License-Identifier: Apache-2.0
//! Vendor `rknpu` DRM driver ABI (driver 0.9.8, DRM GEM mode, /dev/dri/renderD129).
//! Struct layouts and ioctl numbers are interface facts of the kernel ABI (see docs/rknpu.md).
//! All driver access (ioctl, mmap, munmap, raw buffer views) lives in this file.

use anyhow::{bail, Context, Result};
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;

const fn iowr(nr: u64, size: u64) -> u64 {
    (3 << 30) | (size << 16) | (0x64 << 8) | (0x40 + nr)
}

#[repr(C)]
#[derive(Default)]
struct Action {
    flags: u32,
    value: u32,
}

#[repr(C)]
#[derive(Default)]
struct MemCreate {
    handle: u32,
    flags: u32,
    size: u64,
    obj_addr: u64,
    dma_addr: u64,
    sram_size: u64,
    iommu_domain_id: i32,
    core_mask: u32,
}

#[repr(C)]
#[derive(Default)]
struct MemMap {
    handle: u32,
    reserved: u32,
    offset: u64,
}

#[repr(C)]
#[derive(Default)]
struct MemDestroy {
    handle: u32,
    reserved: u32,
    obj_addr: u64,
}

#[repr(C)]
#[derive(Default)]
struct MemSync {
    flags: u32,
    reserved: u32,
    obj_addr: u64,
    offset: u64,
    size: u64,
}

#[repr(C, packed)]
#[derive(Default, Clone, Copy)]
pub struct Task {
    pub flags: u32,
    pub op_idx: u32,
    pub enable_mask: u32,
    pub int_mask: u32,
    pub int_clear: u32,
    pub int_status: u32,
    pub regcfg_amount: u32,
    pub regcfg_offset: u32,
    pub regcmd_addr: u64,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct SubcoreTask {
    pub task_start: u32,
    pub task_number: u32,
}

#[repr(C)]
#[derive(Default)]
pub struct Submit {
    pub flags: u32,
    pub timeout: u32,
    pub task_start: u32,
    pub task_number: u32,
    pub task_counter: u32,
    pub priority: i32,
    pub task_obj_addr: u64,
    pub iommu_domain_id: u32,
    pub reserved: u32,
    pub task_base_addr: u64,
    pub hw_elapse_time: i64,
    pub core_mask: u32,
    pub fence_fd: i32,
    pub subcore_task: [SubcoreTask; 5],
}

const _: () = assert!(std::mem::size_of::<Action>() == 8);
const _: () = assert!(std::mem::size_of::<MemCreate>() == 48);
const _: () = assert!(std::mem::size_of::<MemMap>() == 16);
const _: () = assert!(std::mem::size_of::<MemDestroy>() == 16);
const _: () = assert!(std::mem::size_of::<MemSync>() == 32);
const _: () = assert!(std::mem::size_of::<Task>() == 40);
const _: () = assert!(std::mem::size_of::<Submit>() == 104);

const IOC_ACTION: u64 = iowr(0, 8);
const IOC_SUBMIT: u64 = iowr(1, 104);
const IOC_MEM_CREATE: u64 = iowr(2, 48);
const IOC_MEM_MAP: u64 = iowr(3, 16);
const IOC_MEM_DESTROY: u64 = iowr(4, 16);
const IOC_MEM_SYNC: u64 = iowr(5, 32);

pub const ACT_GET_HW_VERSION: u32 = 0;
pub const ACT_GET_DRV_VERSION: u32 = 1;
pub const ACT_GET_FREQ: u32 = 2;
pub const ACT_RESET: u32 = 6;
pub const ACT_GET_IOMMU_EN: u32 = 18;

pub const MEM_NON_CONTIGUOUS: u32 = 1 << 0;
pub const MEM_CACHEABLE: u32 = 1 << 1;
pub const MEM_KERNEL_MAPPING: u32 = 1 << 3;
pub const MEM_IOMMU: u32 = 1 << 4;
pub const MEM_ZEROING: u32 = 1 << 5;

pub const JOB_PC: u32 = 1 << 0;

pub struct Device {
    file: File,
}

/// A GEM buffer mapped into our address space.
pub struct Buffer {
    fd: i32,
    pub handle: u32,
    pub obj_addr: u64,
    pub dma_addr: u64,
    pub size: usize,
    ptr: *mut u8,
    cacheable: bool,
}

// The mapping is plain memory owned by this process; access is serialised by &mut / & borrows.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Device {
    pub fn open() -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_CLOEXEC)
            .open("/dev/dri/renderD129")
            .context("open /dev/dri/renderD129 (user must be in group render)")?;
        Ok(Device { file })
    }

    fn ioctl<T>(&self, req: u64, arg: &mut T) -> Result<()> {
        // SAFETY: `arg` is a #[repr(C)] struct whose size is encoded in `req` (checked by the const asserts).
        let r = unsafe { libc::ioctl(self.file.as_raw_fd(), req as _, arg as *mut T) };
        if r != 0 {
            bail!("ioctl {req:#x} failed: {}", std::io::Error::last_os_error());
        }
        Ok(())
    }

    pub fn action(&self, id: u32, value: u32) -> Result<u32> {
        let mut a = Action { flags: id, value };
        self.ioctl(IOC_ACTION, &mut a)?;
        Ok(a.value)
    }

    pub fn alloc(&self, size: usize, flags: u32) -> Result<Buffer> {
        let mut c = MemCreate {
            size: size as u64,
            flags,
            ..Default::default()
        };
        self.ioctl(IOC_MEM_CREATE, &mut c)?;
        if c.dma_addr + c.size > 1 << 32 {
            bail!(
                "NPU buffer above 4 GiB IOVA ({:#x}); regcmd address fields are 32-bit",
                c.dma_addr
            );
        }
        let mut m = MemMap {
            handle: c.handle,
            ..Default::default()
        };
        self.ioctl(IOC_MEM_MAP, &mut m)?;
        // SAFETY: mapping a GEM object of c.size bytes through the DRM fd at the offset the driver returned.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                c.size as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                self.file.as_raw_fd(),
                m.offset as libc::off_t,
            )
        };
        if ptr == libc::MAP_FAILED {
            bail!(
                "mmap NPU buffer ({} bytes, flags {flags:#x}): {}",
                c.size,
                std::io::Error::last_os_error()
            );
        }
        Ok(Buffer {
            fd: self.file.as_raw_fd(),
            handle: c.handle,
            obj_addr: c.obj_addr,
            dma_addr: c.dma_addr,
            size: c.size as usize,
            ptr: ptr as *mut u8,
            cacheable: flags & MEM_CACHEABLE != 0,
        })
    }

    pub fn submit(&self, s: &mut Submit) -> Result<()> {
        self.ioctl(IOC_SUBMIT, s)
    }

    /// Cache maintenance for CACHEABLE buffers (no-op otherwise). dir: 1 = to device, 2 = from device.
    pub fn sync(&self, b: &Buffer, dir: u32) -> Result<()> {
        self.sync_range(b, dir, 0, b.size)
    }

    pub fn sync_range(&self, b: &Buffer, dir: u32, offset: usize, size: usize) -> Result<()> {
        if !b.cacheable || size == 0 {
            return Ok(());
        }
        let mut s = MemSync {
            flags: dir,
            obj_addr: b.obj_addr,
            offset: offset as u64,
            size: size as u64,
            ..Default::default()
        };
        self.ioctl(IOC_MEM_SYNC, &mut s)
    }
}

impl Buffer {
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: ptr maps `size` bytes for the lifetime of the Buffer.
        unsafe { std::slice::from_raw_parts(self.ptr, self.size) }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as above; &mut self guarantees exclusive access from this process.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) }
    }
    pub fn write_u64s(&mut self, words: &[u64]) {
        let b = self.bytes_mut();
        for (i, w) in words.iter().enumerate() {
            b[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
    }
    pub fn write_tasks(&mut self, tasks: &[Task]) {
        let b = self.bytes_mut();
        for (i, t) in tasks.iter().enumerate() {
            // SAFETY: Task is packed POD of 40 bytes.
            let raw = unsafe { std::slice::from_raw_parts(t as *const Task as *const u8, 40) };
            b[i * 40..i * 40 + 40].copy_from_slice(raw);
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: unmapping exactly what alloc() mapped; then releasing the GEM handle.
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.size);
            let mut d = MemDestroy {
                handle: self.handle,
                reserved: 0,
                obj_addr: self.obj_addr,
            };
            libc::ioctl(self.fd, IOC_MEM_DESTROY as _, &mut d as *mut MemDestroy);
        }
    }
}
