use std::collections::HashMap;
use std::fmt;
use std::ops::Range;

pub const MAGIC: u32 = 0x5149_5845;
pub const MAX_SUPPORTED_VERSION: u32 = 4;
pub const BLOCK_SIZE: usize = 32;
pub const Q4_BLOCK_BYTES: usize = 2 + BLOCK_SIZE / 2;
pub const DEFAULT_RMS_EPS: f32 = 1e-5;

#[derive(Debug, Clone, PartialEq)]
pub enum FormatError {
    TooShort(usize),
    BadMagic(u32),
    UnsupportedVersion(u32),
    Truncated { what: String, offset: usize },
    BadTensorName(usize),
    TensorTableTooLarge(u64),
    TensorOutOfBounds { name: String, end: usize, file_len: usize },
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort(n) => write!(f, "file too short ({n} bytes)"),
            Self::BadMagic(m) => write!(f, "bad magic 0x{m:08X}, not an EXIQ file"),
            Self::UnsupportedVersion(v) => {
                write!(f, "unsupported EXIQ version {v} (max supported {MAX_SUPPORTED_VERSION})")
            }
            Self::Truncated { what, offset } => write!(f, "truncated file while reading {what} at offset {offset}"),
            Self::BadTensorName(i) => write!(f, "tensor #{i} has an invalid UTF-8 name"),
            Self::TensorTableTooLarge(n) => write!(f, "tensor table claims {n} entries, more than the file can hold"),
            Self::TensorOutOfBounds { name, end, file_len } => {
                write!(f, "tensor '{name}' ends at byte {end}, past end of file ({file_len})")
            }
        }
    }
}

impl std::error::Error for FormatError {}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelMeta {
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rope_theta: f32,

    pub rms_eps: f32,

    pub eos_token_ids: Vec<u32>,
}

impl ModelMeta {

    pub fn legacy_default() -> Self {
        Self {
            dim: 2048,
            hidden_dim: 5632,
            n_layers: 22,
            n_heads: 32,
            n_kv_heads: 4,
            head_dim: 64,
            vocab_size: 32000,
            rope_theta: 10000.0,
            rms_eps: DEFAULT_RMS_EPS,
            eos_token_ids: Vec::new(),
        }
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    fn parse(b: &[u8]) -> Self {
        if b.len() < 32 {
            return Self::legacy_default();
        }
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let mut m = Self {
            dim: u(0) as usize,
            hidden_dim: u(4) as usize,
            n_layers: u(8) as usize,
            n_heads: u(12) as usize,
            n_kv_heads: u(16) as usize,
            head_dim: u(20) as usize,
            vocab_size: u(24) as usize,
            rope_theta: f(28),
            rms_eps: DEFAULT_RMS_EPS,
            eos_token_ids: Vec::new(),
        };
        if b.len() >= 36 {
            let eps = f(32);
            if eps.is_finite() && eps > 0.0 {
                m.rms_eps = eps;
            }
        }
        if b.len() >= 40 {
            let n = u(36) as usize;
            if n <= (b.len() - 40) / 4 {
                m.eos_token_ids = (0..n).map(|i| u(40 + 4 * i)).collect();
            }
        }
        m
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantType {
    F32,
    F16,
    Q4Exis,
    Unknown(u32),
}

impl QuantType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            5 => Self::Q4Exis,
            o => Self::Unknown(o),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub quant: QuantType,

    pub offset: usize,
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn byte_len(&self) -> Option<usize> {
        let n = self.numel();
        match self.quant {
            QuantType::F32 => Some(n * 4),
            QuantType::F16 => Some(n * 2),
            QuantType::Q4Exis if n % BLOCK_SIZE == 0 => Some(n / BLOCK_SIZE * Q4_BLOCK_BYTES),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Header {
    pub version: u32,
    pub meta: ModelMeta,

    pub tokenizer: Option<Range<usize>>,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
}

impl Header {
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8], FormatError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| FormatError::Truncated { what: what.to_string(), offset: self.pos })?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u32(&mut self, what: &str) -> Result<u32, FormatError> {
        Ok(u32::from_le_bytes(self.take(4, what)?.try_into().unwrap()))
    }
    fn u64(&mut self, what: &str) -> Result<u64, FormatError> {
        Ok(u64::from_le_bytes(self.take(8, what)?.try_into().unwrap()))
    }
}

pub fn parse(buf: &[u8]) -> Result<Header, FormatError> {
    if buf.len() < 24 {
        return Err(FormatError::TooShort(buf.len()));
    }
    let mut r = Reader { buf, pos: 0 };
    let magic = r.u32("magic")?;
    if magic != MAGIC {
        return Err(FormatError::BadMagic(magic));
    }
    let version = r.u32("version")?;
    if version > MAX_SUPPORTED_VERSION {
        return Err(FormatError::UnsupportedVersion(version));
    }
    let tensor_count = r.u64("tensor_count")?;
    let meta_size = to_usize(r.u64("meta_size")?, "meta_size")?;
    let tok_size = if version >= 3 { to_usize(r.u64("tokenizer_size")?, "tokenizer_size")? } else { 0 };

    let meta = ModelMeta::parse(r.take(meta_size, "meta")?);

    let tokenizer = if tok_size > 0 {
        let start = r.pos;
        r.take(tok_size, "tokenizer")?;
        Some(start..start + tok_size)
    } else {
        None
    };

    if tensor_count > ((buf.len() - r.pos) / 20) as u64 {
        return Err(FormatError::TensorTableTooLarge(tensor_count));
    }

    let mut tensors = Vec::with_capacity(tensor_count as usize);
    let mut index = HashMap::with_capacity(tensor_count as usize);
    for i in 0..tensor_count as usize {
        let name_len = r.u32("tensor name length")? as usize;
        let name = std::str::from_utf8(r.take(name_len, "tensor name")?)
            .map_err(|_| FormatError::BadTensorName(i))?
            .to_string();
        let n_dims = r.u32("tensor n_dims")? as usize;
        let mut shape = Vec::new();
        for _ in 0..n_dims {
            shape.push(to_usize(r.u64("tensor dim")?, "tensor dim")?);
        }
        let quant = QuantType::from_u32(r.u32("tensor quant type")?);
        let offset = to_usize(r.u64("tensor offset")?, "tensor offset")?;

        let info = TensorInfo { name: name.clone(), shape, quant, offset };
        if let Some(len) = info.byte_len() {
            let end = offset.checked_add(len).unwrap_or(usize::MAX);
            if end > buf.len() {
                return Err(FormatError::TensorOutOfBounds { name, end, file_len: buf.len() });
            }
        }
        index.insert(name, tensors.len());
        tensors.push(info);
    }

    Ok(Header { version, meta, tokenizer, tensors, index })
}

fn to_usize(v: u64, what: &str) -> Result<usize, FormatError> {
    usize::try_from(v).map_err(|_| FormatError::Truncated { what: what.to_string(), offset: 0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn p64(v: &mut Vec<u8>, x: u64) {
        v.extend_from_slice(&x.to_le_bytes());
    }

    fn build(with_ext: bool) -> Vec<u8> {
        let mut meta = Vec::new();
        for x in [64u32, 128, 2, 4, 2, 16, 100] {
            p32(&mut meta, x);
        }
        meta.extend_from_slice(&10000.0f32.to_le_bytes());
        if with_ext {
            meta.extend_from_slice(&1e-6f32.to_le_bytes());
            p32(&mut meta, 2);
            p32(&mut meta, 7);
            p32(&mut meta, 9);
        }
        let tok = b"{}";

        let mut table = Vec::new();
        p32(&mut table, 1);
        table.extend_from_slice(b"w");
        p32(&mut table, 2);
        p64(&mut table, 2);
        p64(&mut table, 32);
        p32(&mut table, 5);

        let header_len = 32 + meta.len() + tok.len() + table.len() + 8;
        let data_off = (header_len + 127) & !127;
        p64(&mut table, data_off as u64);

        let mut out = Vec::new();
        p32(&mut out, MAGIC);
        p32(&mut out, 4);
        p64(&mut out, 1);
        p64(&mut out, meta.len() as u64);
        p64(&mut out, tok.len() as u64);
        out.extend_from_slice(&meta);
        out.extend_from_slice(tok);
        out.extend_from_slice(&table);
        out.resize(data_off, 0);
        out.extend(std::iter::repeat(0u8).take(2 * Q4_BLOCK_BYTES));
        out
    }

    #[test]
    fn parses_legacy_meta() {
        let h = parse(&build(false)).unwrap();
        assert_eq!(h.version, 4);
        assert_eq!(h.meta.dim, 64);
        assert_eq!(h.meta.vocab_size, 100);
        assert_eq!(h.meta.rms_eps, DEFAULT_RMS_EPS);
        assert!(h.meta.eos_token_ids.is_empty());
        assert_eq!(h.tokenizer.as_ref().map(|r| r.len()), Some(2));
        let t = h.tensor("w").unwrap();
        assert_eq!(t.quant, QuantType::Q4Exis);
        assert_eq!(t.shape, vec![2, 32]);
        assert_eq!(t.byte_len(), Some(36));
        assert_eq!(t.offset % 128, 0);
    }

    #[test]
    fn parses_extended_meta() {
        let h = parse(&build(true)).unwrap();
        assert!((h.meta.rms_eps - 1e-6).abs() < 1e-12);
        assert_eq!(h.meta.eos_token_ids, vec![7, 9]);
    }

    #[test]
    fn rejects_bad_magic_and_truncation() {
        let mut b = build(false);
        b[0] ^= 0xFF;
        assert!(matches!(parse(&b), Err(FormatError::BadMagic(_))));

        let ok = build(false);
        assert!(parse(&ok[..ok.len() - 10]).is_err());
        assert!(matches!(parse(&ok[..10]), Err(FormatError::TooShort(10))));
    }
}
