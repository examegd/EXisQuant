use std::ffi::c_void;

use super::{cuda_memcpy_h2d, gpu_mem_free_bytes, CudaBuffer, KvPager, KV_MAX_PAGES, KV_PAGE, KV_VRAM_RESERVE};

pub const HOST_FULL: &str = "host KV budget exceeded";

pub struct ExKv {

    pager: KvPager,
    page_bytes: usize,

    gpu: Vec<Option<CudaBuffer>>,

    host: Vec<Option<Vec<u8>>>,

    dead: Vec<bool>,

    pool: Vec<CudaBuffer>,

    active: Vec<usize>,
    dirty: bool,
    n_resident: usize,
    host_bytes: usize,
    host_limit: usize,

    saved_upto: usize,
}

impl ExKv {
    pub fn new(n_layers: usize, n_kv_heads: usize, head_dim: usize, host_limit_bytes: usize) -> Option<Self> {
        let pager = KvPager::new(n_layers, n_kv_heads, head_dim)?;
        let page_bytes = pager.page_bytes;
        Some(Self {
            pager,
            page_bytes,
            gpu: Vec::new(),
            host: Vec::new(),
            dead: Vec::new(),
            pool: Vec::new(),
            active: Vec::new(),
            dirty: false,
            n_resident: 0,
            host_bytes: 0,
            host_limit: host_limit_bytes,
            saved_upto: 0,
        })
    }

    pub fn handle(&self) -> &KvPager {
        &self.pager
    }

    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    pub fn n_pages(&self) -> usize {
        self.gpu.len()
    }

    pub fn n_resident(&self) -> usize {
        self.n_resident
    }

    pub fn host_bytes(&self) -> usize {
        self.host_bytes
    }

    pub fn vram_bytes(&self) -> usize {
        (self.n_resident + self.pool.len()) * self.page_bytes
    }

    pub fn is_resident(&self, p: usize) -> bool {
        self.gpu.get(p).map_or(false, |g| g.is_some())
    }

    pub fn has_host(&self, p: usize) -> bool {
        self.host.get(p).map_or(false, |h| h.is_some())
    }

    pub fn is_dead(&self, p: usize) -> bool {
        self.dead.get(p).copied().unwrap_or(false)
    }

    pub fn n_forgotten(&self) -> usize {
        self.dead.iter().filter(|&&d| d).count()
    }

    pub fn forget(&mut self, p: usize) -> Result<(), String> {
        if p >= self.gpu.len() {
            return Err(format!("page {p} does not exist"));
        }
        if self.is_resident(p) {
            return Err(format!("page {p} is resident, cannot forget"));
        }
        if let Some(h) = self.host[p].take() {
            self.host_bytes -= h.len();
        }
        self.dead[p] = true;
        Ok(())
    }

    pub fn resident_flags(&self) -> Vec<bool> {
        self.gpu.iter().map(|g| g.is_some()).collect()
    }

    pub fn active(&self) -> &[usize] {
        &self.active
    }

    pub fn can_alloc_page(&self) -> bool {
        !self.pool.is_empty() || gpu_mem_free_bytes() >= self.page_bytes + KV_VRAM_RESERVE
    }

    fn take_buffer(&mut self) -> Result<CudaBuffer, String> {
        if let Some(b) = self.pool.pop() {
            return Ok(b);
        }
        if gpu_mem_free_bytes() < self.page_bytes + KV_VRAM_RESERVE {
            return Err("out of VRAM for KV pages".to_string());
        }
        CudaBuffer::new(self.page_bytes).ok_or_else(|| "failed to allocate a KV page".to_string())
    }

    pub fn append_page(&mut self) -> Result<usize, String> {
        let idx = self.gpu.len();
        if idx >= KV_MAX_PAGES {
            return Err("maximum number of KV pages reached".to_string());
        }
        let buf = self.take_buffer()?;
        self.gpu.push(Some(buf));
        self.host.push(None);
        self.dead.push(false);
        self.n_resident += 1;
        self.active.push(idx);
        self.dirty = true;
        Ok(idx)
    }

    pub fn save_to_host(&mut self, p: usize) -> Result<(), String> {
        if self.has_host(p) {
            return Ok(());
        }
        let Some(buf) = self.gpu.get(p).and_then(|g| g.as_ref()) else {
            return Err(format!("page {p} is not resident"));
        };
        if self.host_bytes + self.page_bytes > self.host_limit {
            return Err(HOST_FULL.to_string());
        }
        let mut v = vec![0u8; self.page_bytes];
        buf.copy_to_host(&mut v[..]);
        self.host[p] = Some(v);
        self.host_bytes += self.page_bytes;
        Ok(())
    }

    pub fn save_full_pages(&mut self, full_pages: usize) -> Result<(), String> {
        let upto = full_pages.min(self.gpu.len());
        while self.saved_upto < upto {
            let p = self.saved_upto;
            if self.is_resident(p) {
                self.save_to_host(p)?;
            }
            self.saved_upto += 1;
        }
        Ok(())
    }

    pub fn evict(&mut self, p: usize) -> Result<(), String> {
        if !self.is_resident(p) {
            return Ok(());
        }
        if !self.has_host(p) {
            return Err(format!("page {p} has no host copy, cannot evict"));
        }
        if let Some(buf) = self.gpu[p].take() {
            self.pool.push(buf);
        }
        self.n_resident -= 1;
        self.active.retain(|&a| a != p);
        self.dirty = true;
        Ok(())
    }

    pub fn fetch(&mut self, p: usize) -> Result<(), String> {
        if self.is_resident(p) {
            return Ok(());
        }
        if p >= self.gpu.len() || !self.has_host(p) {
            return Err(format!("page {p} has no host copy to fetch"));
        }
        let buf = self.take_buffer()?;
        if let Some(h) = self.host[p].as_ref() {
            buf.copy_from_host(&h[..]);
        }
        self.gpu[p] = Some(buf);
        self.n_resident += 1;
        if let Err(i) = self.active.binary_search(&p) {
            self.active.insert(i, p);
        }
        self.dirty = true;
        Ok(())
    }

    pub fn truncate_to_pages(&mut self, keep: usize) {
        while self.gpu.len() > keep {
            if let Some(Some(buf)) = self.gpu.pop() {
                self.pool.push(buf);
                self.n_resident -= 1;
            }
            if let Some(Some(h)) = self.host.pop() {
                self.host_bytes -= h.len();
            }
            self.dead.pop();
        }
        self.saved_upto = self.saved_upto.min(keep);
        let before = self.active.len();
        self.active.retain(|&a| a < keep);
        if self.active.len() != before {
            self.dirty = true;
        }
    }

    pub fn commit_table(&mut self) {
        if !self.dirty {
            return;
        }
        let addrs: Vec<u64> = self
            .active
            .iter()
            .map(|&p| self.gpu[p].as_ref().map_or(0, |b| b.ptr as u64))
            .collect();
        if !addrs.is_empty() {
            unsafe {
                cuda_memcpy_h2d(self.pager.table.ptr, addrs.as_ptr() as *const c_void, addrs.len() * 8);
            }
        }
        self.dirty = false;
    }

    pub fn compact_pos(&self, real_pos: usize) -> Option<usize> {
        let page = real_pos / KV_PAGE;
        self.active.binary_search(&page).ok().map(|rank| rank * KV_PAGE + real_pos % KV_PAGE)
    }
}
