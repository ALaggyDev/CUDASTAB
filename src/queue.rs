use cuda_core::{DeviceBuffer, DeviceCopy, DriverError, Stream, memory::memcpy_dtoh_async};
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
pub struct HostQueue<T: DeviceCopy> {
    pub count: DeviceBuffer<u32>,
    pub queue: DeviceBuffer<T>,
}

impl<T: DeviceCopy> HostQueue<T> {
    pub fn new(stream: &Stream, queue_size: usize) -> Result<Self, DriverError> {
        Ok(Self {
            count: DeviceBuffer::zeroed(stream, 1)?,
            queue: DeviceBuffer::zeroed(stream, queue_size)?,
        })
    }

    pub fn queue_size(&self) -> usize {
        self.queue.len()
    }

    pub fn count(&self, stream: &Stream) -> Result<usize, DriverError> {
        let mut count = [0];
        self.count.copy_to_host(stream, &mut count)?;

        let mut count = count[0] as usize;
        if count > self.queue.len() {
            eprintln!(
                "WARNING: The number of output elements ({}) exceeds the size of the device buffer ({})! {} output(s) are discarded.",
                count,
                self.queue.len(),
                count - self.queue.len()
            );
            count = self.queue.len();
        }

        Ok(count)
    }

    pub fn copy_to_host(&self, stream: &Stream) -> Result<Vec<T>, DriverError> {
        let count = self.count(stream)?;
        if count == 0 {
            return Ok(Vec::new());
        }

        let mut vec: Vec<T> = Vec::with_capacity(count);

        unsafe {
            memcpy_dtoh_async(
                vec.as_mut_ptr(),
                self.queue.cu_deviceptr(),
                count * size_of::<T>(),
                stream.cu_stream(),
            )?;
            stream.synchronize()?;
            vec.set_len(count);
        }

        Ok(vec)
    }

    pub fn clear(&mut self, stream: &Stream) -> Result<(), DriverError> {
        self.count.zero_async(stream)
    }

    pub fn device(&mut self) -> DeviceQueue<T> {
        DeviceQueue {
            count: self.count.cu_deviceptr() as *mut u32,
            queue: self.queue.cu_deviceptr() as *mut T,
            queue_size: self.queue.len(),
        }
    }
}

#[derive(Clone, Copy)]
pub struct DeviceQueue<T: DeviceCopy> {
    count: *mut u32,
    queue: *mut T,
    queue_size: usize,
}

impl<T: DeviceCopy> DeviceQueue<T> {
    pub fn push(&mut self, val: T) {
        let atomic = unsafe { DeviceAtomicU32::from_ptr(self.count) };
        let len = atomic.fetch_add(1, AtomicOrdering::Relaxed) as usize;
        if len < self.queue_size {
            unsafe { *self.queue.add(len) = val };
        }
    }
}
