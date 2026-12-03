use crate::runtime::{Borrowed, Manifest, host, verified};
use anyhow::{Context, Result, ensure};
use clap::Args as ClapArgs;
use pjrt::{Buffer, Client, LoadedExecutable, Program, ProgramFormat};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};

#[derive(ClapArgs)]
pub struct Args {
    #[arg(long)]
    plugin: PathBuf,
    #[arg(long)]
    artifact: PathBuf,
    #[arg(long, default_value_t = 10)]
    iterations: usize,
    #[arg(long)]
    report: PathBuf,
}
pub fn run(a: Args) -> Result<()> {
    ensure!(a.iterations > 0, "iterations must be positive");
    let m: Manifest = serde_json::from_slice(&fs::read(a.artifact.join("manifest.json"))?)?;
    let api = pjrt::plugin(a.plugin.to_str().context("plugin path encoding")?).load()?;
    let client = Client::builder(&api).build()?;
    let platform = client.platform_name()?;
    ensure!(
        platform.to_lowercase() == m.platform,
        "expected {}, got {platform}",
        m.platform
    );
    let code = verified(&a.artifact.join(&m.module), &m.module_sha256)?;
    let program = Program::new(ProgramFormat::MLIR, code.as_slice());
    let start = Instant::now();
    let executable = LoadedExecutable::builder(&client, &program).build()?;
    let compile_ms = start.elapsed().as_secs_f64() * 1e3;
    eprintln!("compiled in {compile_ms:.2} ms");
    let start = Instant::now();
    let mut inputs: Vec<Buffer> = Vec::new();
    for op in &m.inputs {
        inputs.push(
            host(verified(&a.artifact.join(&op.file), &op.sha256)?, op)?
                .to_sync(&client)
                .copy()?,
        );
    }
    eprintln!("uploaded {} operands", inputs.len());
    let upload_ms = start.elapsed().as_secs_f64() * 1e3;
    let mut samples = Vec::new();
    let mut values = Vec::new();
    for i in 0..a.iterations + 3 {
        eprintln!("execute {i}");
        let start = Instant::now();
        let out = executable.execution(Borrowed(&inputs)).run_sync()?;
        let execute_ms = start.elapsed().as_secs_f64() * 1e3;
        ensure!(
            out.len() == 1 && out[0].len() == 1,
            "unexpected output arity"
        );
        let output = out[0][0].to_host_sync(None)?;
        values = output.read_f32()?.to_vec();
        ensure!(
            values.len() == m.output_shape.iter().product::<usize>(),
            "output shape mismatch"
        );
        if m.normalize {
            let dim = *m.output_shape.last().context("missing output shape")?;
            for row in values.chunks_exact_mut(dim) {
                let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
                for v in row {
                    *v /= norm;
                }
            }
        }
        ensure!(values.iter().all(|v| v.is_finite()), "nonfinite output");
        if i >= 3 {
            samples.push(json!({"execute_ms":execute_ms,"execute_download_normalize_ms":start.elapsed().as_secs_f64()*1e3}));
        }
    }
    let max_abs = m
        .reference
        .as_ref()
        .map(|reference| -> Result<f32> {
            ensure!(reference.len() == values.len(), "reference shape mismatch");
            Ok(reference
                .iter()
                .zip(&values)
                .map(|(a, b)| (a - b).abs())
                .fold(0., f32::max))
        })
        .transpose()?;
    if let Some(error) = max_abs {
        ensure!(error <= 0.005, "reference error {error}");
    }
    let report = json!({"platform":platform,"api_version":format!("{:?}",api.version()),"plugin_sha256":format!("{:x}",Sha256::digest(fs::read(&a.plugin)?)),"manifest_sha256":format!("{:x}",Sha256::digest(fs::read(a.artifact.join("manifest.json"))?)),"python_in_runtime":false,"compile_ms":compile_ms,"upload_ms":upload_ms,"resident_operand_count":inputs.len(),"warmups":3,"samples":samples,"max_abs_error":max_abs,"output":values});
    fs::write(&a.report, serde_json::to_vec_pretty(&report)?)?;
    println!(
        "platform={platform} compile_ms={compile_ms:.2} max_abs={max_abs:?}; report={}",
        a.report.display()
    );
    Ok(())
}
