use anyhow::{Context, Result, ensure};
use pjrt::{Buffer, Client, HostBuffer, LoadedExecutable, Program, ProgramFormat};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
#[derive(Clone, Deserialize)]
pub struct Operand {
    pub file: String,
    pub dtype: String,
    pub shape: Vec<i64>,
    pub sha256: String,
}
#[derive(Clone, Deserialize)]
pub struct Manifest {
    pub schema: Option<u32>,
    pub source_sha256: Option<String>,
    pub attention: Option<String>,
    pub platform: String,
    pub module: String,
    pub module_sha256: String,
    pub inputs: Vec<Operand>,
    pub reference: Option<Vec<f32>>,
    pub normalize: bool,
    pub output_shape: Vec<usize>,
}
pub fn verified(path: &Path, expected: &str) -> Result<Vec<u8>> {
    let data = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        format!("{:x}", Sha256::digest(&data)) == expected,
        "hash mismatch: {}",
        path.display()
    );
    Ok(data)
}
pub fn host(data: Vec<u8>, op: &Operand) -> Result<HostBuffer> {
    let elements = op.shape.iter().try_fold(1usize, |a, &d| -> Result<usize> {
        ensure!(d > 0, "invalid dimension");
        a.checked_mul(d as usize).context("shape overflow")
    })?;
    let dims = Some(op.shape.clone());
    Ok(match op.dtype.as_str() {
        "float32" => {
            ensure!(
                data.len() == elements.checked_mul(4).context("byte count overflow")?,
                "invalid bytes"
            );
            HostBuffer::from_data(
                data.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect(),
                dims,
                None,
            )
        }
        "int32" => {
            ensure!(
                data.len() == elements.checked_mul(4).context("byte count overflow")?,
                "invalid bytes"
            );
            HostBuffer::from_data(
                data.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| i32::from_le_bytes(*c))
                    .collect(),
                dims,
                None,
            )
        }
        "bfloat16" => {
            ensure!(
                data.len() == elements.checked_mul(2).context("byte count overflow")?,
                "invalid bytes"
            );
            HostBuffer::from_data(
                data.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| half::bf16::from_bits(u16::from_le_bytes(*c)))
                    .collect(),
                dims,
                None,
            )
        }
        other => anyhow::bail!("unsupported dtype {other}"),
    })
}
// Keep operands resident and alive until the synchronous completion event returns.
pub struct Borrowed<'a>(pub &'a Vec<Buffer>);
impl pjrt::ExecutionInputs for Borrowed<'_> {
    fn buffer_ptrs(&self) -> Vec<Vec<*mut pjrt_sys::PJRT_Buffer>> {
        pjrt::ExecutionInputs::buffer_ptrs(self.0)
    }
    fn non_donatable_input_indices(&self) -> Vec<i64> {
        (0..self.0.len() as i64).collect()
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn operand(dtype: &str, shape: Vec<i64>) -> Operand {
        Operand {
            file: String::new(),
            dtype: dtype.into(),
            shape,
            sha256: String::new(),
        }
    }

    #[test]
    fn rejects_invalid_operand_sizes_before_ffi() {
        assert!(host(vec![0; 3], &operand("float32", vec![1])).is_err());
        assert!(host(vec![0; 4], &operand("float32", vec![2])).is_err());
        assert!(host(vec![], &operand("float32", vec![-1])).is_err());
        assert!(host(vec![], &operand("float32", vec![i64::MAX, 4])).is_err());
        assert!(host(vec![0; 4], &operand("unknown", vec![1])).is_err());
    }

    #[test]
    fn decodes_little_endian_operands() {
        let b = host(1.25f32.to_le_bytes().to_vec(), &operand("float32", vec![1])).unwrap();
        assert_eq!(b.read_f32().unwrap(), &[1.25]);
        let b = host(
            half::bf16::from_f32(1.25).to_bits().to_le_bytes().to_vec(),
            &operand("bfloat16", vec![1]),
        )
        .unwrap();
        if let HostBuffer::BF16(values) = b {
            assert_eq!(values.data()[0].to_f32(), 1.25);
        } else {
            panic!("wrong operand type");
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize)]
pub struct Shape {
    pub tokens: usize,
    pub batch: usize,
}
#[derive(Clone, Deserialize)]
pub struct FileHash {
    pub file: PathBuf,
    pub sha256: String,
}
#[derive(Clone, Deserialize)]
pub struct Bundle {
    pub schema: u32,
    pub model_id: String,
    pub tokenizer: FileHash,
    pub query_prefix: String,
    pub passage_prefix: String,
    pub escape_special_tokens: bool,
    pub vocab_size: usize,
    pub embedding_dim: usize,
    pub max_length: usize,
    pub artifacts: Vec<PathBuf>,
}
impl Bundle {
    pub fn read(root: &Path) -> Result<Self> {
        let b: Self = serde_json::from_slice(&fs::read(root.join("bundle.json"))?)?;
        ensure!(
            b.schema == 1 && !b.model_id.is_empty(),
            "invalid bundle identity"
        );
        ensure!(
            (1..=32768).contains(&b.max_length) && (1..=4096).contains(&b.embedding_dim),
            "invalid bundle limits"
        );
        ensure!(
            (2..=i32::MAX as usize).contains(&b.vocab_size),
            "invalid vocabulary size"
        );
        ensure!(
            !b.artifacts.is_empty() && b.artifacts.len() <= 256,
            "invalid shape count"
        );
        Ok(b)
    }
}
pub fn within(root: &Path, relative: &Path) -> Result<PathBuf> {
    ensure!(!relative.is_absolute(), "artifact path must be relative");
    let path = root.join(relative).canonicalize()?;
    ensure!(
        path.starts_with(root.canonicalize()?),
        "artifact escapes bundle root"
    );
    Ok(path)
}
struct Inputs<'a>(Vec<&'a Buffer>);
impl pjrt::ExecutionInputs for Inputs<'_> {
    fn buffer_ptrs(&self) -> Vec<Vec<*mut pjrt_sys::PJRT_Buffer>> {
        vec![
            self.0
                .iter()
                .map(|b| pjrt::ExecutionInputs::buffer_ptrs(*b)[0][0])
                .collect(),
        ]
    }
    fn non_donatable_input_indices(&self) -> Vec<i64> {
        (0..self.0.len() as i64).collect()
    }
}
#[derive(Clone, Copy, Default, Serialize)]
pub struct Timings {
    pub upload_ms: f64,
    pub execute_ms: f64,
    pub download_ms: f64,
}
pub struct Phase {
    pub name: &'static str,
    pub at: Instant,
    pub duration: Duration,
}
pub struct Output {
    pub phases: Vec<Phase>,
    pub vectors: Vec<Vec<f32>>,
    pub timings: Timings,
}
pub struct Engine {
    client: Client,
    weights: Vec<Buffer>,
    executables: BTreeMap<Shape, LoadedExecutable>,
    vocab_size: usize,
    dimensions: usize,
}
impl Engine {
    pub fn load(
        plugin: &Path,
        root: &Path,
        bundle: &Bundle,
    ) -> Result<(Self, BTreeMap<usize, f64>)> {
        let api = pjrt::plugin(plugin.to_str().context("invalid plugin path")?).load()?;
        let client = Client::builder(&api).build()?;
        let mut engine = Self {
            client,
            weights: Vec::new(),
            executables: BTreeMap::new(),
            vocab_size: bundle.vocab_size,
            dimensions: bundle.embedding_dim,
        };
        let mut policy: Option<(Option<String>, Option<String>)> = None;
        let mut signature: Option<Vec<(String, String, Vec<i64>)>> = None;
        for relative in &bundle.artifacts {
            let dir = within(root, relative)?;
            let m: Manifest = serde_json::from_slice(&fs::read(dir.join("manifest.json"))?)?;
            ensure!(
                m.platform == engine.client.platform_name()?.to_lowercase(),
                "plugin platform mismatch"
            );
            ensure!(
                m.inputs.len() >= 2 && m.normalize,
                "not an embedding artifact"
            );
            ensure!(m.schema == Some(1), "unsupported artifact schema");
            let current_policy = (m.source_sha256.clone(), m.attention.clone());
            if let Some(previous) = &policy {
                ensure!(
                    *previous == current_policy,
                    "shape artifacts use different source/attention policies"
                );
            } else {
                policy = Some(current_policy);
            }
            let n = m.inputs.len();
            let ids = &m.inputs[n - 2];
            let lengths = &m.inputs[n - 1];
            ensure!(
                ids.dtype == "int32" && lengths.dtype == "int32" && ids.shape.len() == 2,
                "invalid dynamic operands"
            );
            let b = usize::try_from(ids.shape[0])?;
            let s = usize::try_from(ids.shape[1])?;
            ensure!(
                (1..=8).contains(&b) && (1..=bundle.max_length).contains(&s),
                "invalid serving shape"
            );
            ensure!(
                lengths.shape == vec![b as i64] && m.output_shape == vec![b, bundle.embedding_dim],
                "invalid output/length shape"
            );
            let sig: Vec<_> = m.inputs[..n - 2]
                .iter()
                .map(|op| (op.sha256.clone(), op.dtype.clone(), op.shape.clone()))
                .collect();
            if let Some(previous) = &signature {
                ensure!(*previous == sig, "shape artifacts use different weights");
            } else {
                for op in &m.inputs[..n - 2] {
                    let file =
                        within(root, dir.join(&op.file).strip_prefix(root.canonicalize()?)?)?;
                    engine.weights.push(
                        host(verified(&file, &op.sha256)?, op)?
                            .to_sync(&engine.client)
                            .copy()?,
                    );
                }
                signature = Some(sig);
            }
            let module = dir.join(&m.module).canonicalize()?;
            ensure!(
                module.starts_with(root.canonicalize()?),
                "module escapes bundle"
            );
            let code = verified(&module, &m.module_sha256)?;
            let program = Program::new(ProgramFormat::MLIR, code.as_slice());
            let executable = LoadedExecutable::builder(&engine.client, &program).build()?;
            let shape = Shape {
                batch: b,
                tokens: s,
            };
            ensure!(
                engine.executables.insert(shape, executable).is_none(),
                "duplicate shape"
            );
        }
        let shapes = engine.shapes();
        ensure!(
            shapes.iter().any(|s| s.tokens == bundle.max_length),
            "max_length has no executable"
        );
        for shape in &shapes {
            ensure!(
                engine.executables.contains_key(&Shape {
                    tokens: shape.tokens,
                    batch: 1
                }),
                "each length needs batch one"
            );
        }
        let mut costs = BTreeMap::new();
        for shape in shapes {
            let rows = vec![vec![1]; shape.batch];
            let mut samples = Vec::new();
            for _ in 0..3 {
                let start = Instant::now();
                engine.forward(shape, &rows)?;
                samples.push(start.elapsed().as_secs_f64() * 1000.);
            }
            if shape.batch == 1 {
                costs.insert(shape.tokens, samples[1].max(samples[2]).max(0.001));
            }
            eprintln!(
                "{}",
                serde_json::json!({"event":"shape_ready","shape":shape,"warmup_ms":samples})
            );
        }
        Ok((engine, costs))
    }
    pub fn shapes(&self) -> Vec<Shape> {
        self.executables.keys().copied().collect()
    }
    pub fn forward(&mut self, shape: Shape, rows: &[Vec<u32>]) -> Result<Output> {
        let prepare = Instant::now();
        ensure!(
            !rows.is_empty() && rows.len() <= shape.batch,
            "invalid row count"
        );
        let mut ids = vec![1i32; shape.batch * shape.tokens];
        let mut lengths = vec![1i32; shape.batch];
        for (i, row) in rows.iter().enumerate() {
            ensure!(
                !row.is_empty() && row.len() <= shape.tokens,
                "input length outside shape"
            );
            lengths[i] = row.len() as i32;
            for (j, &id) in row.iter().enumerate() {
                ensure!((id as usize) < self.vocab_size, "token outside vocabulary");
                ids[i * shape.tokens + j] = id as i32;
            }
        }
        let start = Instant::now();
        let dynamic = [
            HostBuffer::from_data(
                ids,
                Some(vec![shape.batch as i64, shape.tokens as i64]),
                None,
            )
            .to_sync(&self.client)
            .copy()?,
            HostBuffer::from_data(lengths, Some(vec![shape.batch as i64]), None)
                .to_sync(&self.client)
                .copy()?,
        ];
        let execute = Instant::now();
        let inputs = Inputs(self.weights.iter().chain(dynamic.iter()).collect());
        let out = self
            .executables
            .get(&shape)
            .context("unwarmed shape")?
            .execution(inputs)
            .run_sync()?;
        let download = Instant::now();
        ensure!(out.len() == 1 && out[0].len() == 1, "invalid output arity");
        let host = out[0][0].to_host_sync(None)?;
        let values = host.read_f32()?;
        ensure!(
            values.len() == shape.batch * self.dimensions,
            "invalid output size"
        );
        let mut vectors = Vec::with_capacity(rows.len());
        for row in values.chunks_exact(self.dimensions).take(rows.len()) {
            ensure!(row.iter().all(|v| v.is_finite()), "nonfinite embedding");
            let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            ensure!(norm.is_finite() && norm > 1e-12, "invalid embedding norm");
            vectors.push(row.iter().map(|v| v / norm).collect());
        }
        let finished = Instant::now();
        Ok(Output {
            phases: vec![
                Phase {
                    name: "batch.prepare",
                    at: prepare,
                    duration: start.duration_since(prepare),
                },
                Phase {
                    name: "batch.upload",
                    at: start,
                    duration: execute.duration_since(start),
                },
                Phase {
                    name: "batch.execute",
                    at: execute,
                    duration: download.duration_since(execute),
                },
                Phase {
                    name: "batch.download_normalize",
                    at: download,
                    duration: finished.duration_since(download),
                },
            ],
            vectors,
            timings: Timings {
                upload_ms: execute.duration_since(start).as_secs_f64() * 1000.,
                execute_ms: download.duration_since(execute).as_secs_f64() * 1000.,
                download_ms: download.elapsed().as_secs_f64() * 1000.,
            },
        })
    }
}
