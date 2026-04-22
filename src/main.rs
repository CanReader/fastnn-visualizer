use std::path::PathBuf;
use std::sync::{Arc, RwLock};
use std::time::Instant;

use anyhow::Result;
use axum::{
    extract::{Path, State},
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use rand::Rng;
use serde::{Deserialize, Serialize};
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;
use tower_http::trace::TraceLayer;

use fastnn::autograd::graph;
use fastnn::data::{MnistDataset, MnistSplit};
use fastnn::nn::{Linear, Module};
use fastnn::optim::{Adam, Optimizer};
use fastnn::prelude::*;
use fastnn::serialize::{load_tensors, save_tensors};

// Model architecture is user-configurable. The hidden layers can be any
// sequence of sizes; activation is applied globally to every hidden layer.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
struct ModelConfig {
    hidden_sizes: Vec<usize>,
    activation: ActivationKind,
    // Cached off the last training run so the UI can show it before a new run.
    #[serde(default)]
    test_accuracy: f32,
}

impl Default for ModelConfig {
    fn default() -> Self {
        ModelConfig {
            hidden_sizes: vec![256, 128],
            activation: ActivationKind::Relu,
            test_accuracy: 0.0,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(rename_all = "lowercase")]
enum ActivationKind {
    Relu,
    Sigmoid,
    Tanh,
    Gelu,
    Silu,
    LeakyRelu,
}

impl ActivationKind {
    fn apply(self, t: &Tensor) -> Tensor {
        match self {
            ActivationKind::Relu => t.relu(),
            ActivationKind::Sigmoid => t.sigmoid(),
            ActivationKind::Tanh => t.tanh_act(),
            ActivationKind::Gelu => t.gelu(),
            ActivationKind::Silu => t.silu(),
            ActivationKind::LeakyRelu => t.leaky_relu(0.01),
        }
    }

    fn label(self) -> &'static str {
        match self {
            ActivationKind::Relu => "relu",
            ActivationKind::Sigmoid => "sigmoid",
            ActivationKind::Tanh => "tanh",
            ActivationKind::Gelu => "gelu",
            ActivationKind::Silu => "silu",
            ActivationKind::LeakyRelu => "leaky_relu",
        }
    }
}

// Variable-depth MLP. Hidden layers use the configured activation; the final
// output layer is plain Linear (CrossEntropyLoss applies softmax internally).
struct MnistMlp {
    layers: Vec<Linear>,
    activation: ActivationKind,
}

impl MnistMlp {
    fn from_config(cfg: &ModelConfig) -> Self {
        assert!(!cfg.hidden_sizes.is_empty(), "at least one hidden layer");
        let mut layers = Vec::new();
        let mut prev = 784;
        for &h in &cfg.hidden_sizes {
            layers.push(Linear::new(prev, h));
            prev = h;
        }
        layers.push(Linear::new(prev, 10));
        MnistMlp { layers, activation: cfg.activation }
    }

    // Returns (logits, last_hidden_activation). The last_hidden is what the
    // frontend renders as the middle column.
    fn forward_with_hidden(&self, x: &Tensor) -> (Tensor, Tensor) {
        let n = self.layers.len();
        let mut h = self.layers[0].forward(x);
        h = self.activation.apply(&h);
        let mut last_hidden = h.clone();

        for i in 1..n - 1 {
            h = self.layers[i].forward(&h);
            h = self.activation.apply(&h);
            last_hidden = h.clone();
        }

        let logits = self.layers[n - 1].forward(&h);
        (logits, last_hidden)
    }

    fn forward(&self, x: &Tensor) -> Tensor {
        self.forward_with_hidden(x).0
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        self.layers.iter_mut().flat_map(|l| l.parameters_mut()).collect()
    }

    fn save(&self, path: &std::path::Path) -> Result<()> {
        use std::collections::HashMap;
        let mut params = HashMap::new();
        for (i, layer) in self.layers.iter().enumerate() {
            params.insert(format!("layer_{}_weight", i), layer.weight.clone());
            if let Some(ref b) = layer.bias {
                params.insert(format!("layer_{}_bias", i), b.clone());
            }
        }
        save_tensors(&params, path).map_err(|e| anyhow::anyhow!(e))?;
        Ok(())
    }

    fn try_load(&mut self, path: &std::path::Path) -> Result<()> {
        let loaded = load_tensors(path).map_err(|e| anyhow::anyhow!(e))?;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let wkey = format!("layer_{}_weight", i);
            let bkey = format!("layer_{}_bias", i);
            let w = loaded.get(&wkey)
                .ok_or_else(|| anyhow::anyhow!("checkpoint missing {}", wkey))?;
            if w.shape() != layer.weight.shape() {
                return Err(anyhow::anyhow!(
                    "shape mismatch for {}: ckpt {:?}, model {:?}",
                    wkey, w.shape(), layer.weight.shape()
                ));
            }
            layer.weight.set_data_from_vec(w.to_vec());
            if let Some(ref mut b) = layer.bias {
                let bv = loaded.get(&bkey)
                    .ok_or_else(|| anyhow::anyhow!("checkpoint missing {}", bkey))?;
                b.set_data_from_vec(bv.to_vec());
            }
        }
        Ok(())
    }
}

// Random affine warp on a 28x28 image. Ranges picked by eye: enough variation
// to broaden the distribution, not so much it ruins the identity of the digit.
fn augment_image(src: &[f32], rng: &mut rand::rngs::ThreadRng) -> Vec<f32> {
    const SZ: usize = 28;
    let dx = rng.gen_range(-2.0_f32..=2.0);
    let dy = rng.gen_range(-2.0_f32..=2.0);
    let angle = rng.gen_range(-0.21_f32..=0.21);
    let shear = rng.gen_range(-0.15_f32..=0.15);
    let scale = rng.gen_range(0.9_f32..=1.1);

    let cx = 13.5_f32;
    let cy = 13.5_f32;
    let cos_a = angle.cos();
    let sin_a = angle.sin();

    let mut out = vec![0.0f32; SZ * SZ];
    for y in 0..SZ {
        for x in 0..SZ {
            let mut px = x as f32 - cx;
            let mut py = y as f32 - cy;
            px /= scale;
            py /= scale;
            px -= shear * py;
            let rx =  cos_a * px + sin_a * py;
            let ry = -sin_a * px + cos_a * py;
            let sx = rx + cx - dx;
            let sy = ry + cy - dy;
            out[y * SZ + x] = bilinear_sample(src, SZ, SZ, sx, sy);
        }
    }
    out
}

fn bilinear_sample(img: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    if x < 0.0 || y < 0.0 || x > (w - 1) as f32 || y > (h - 1) as f32 {
        return 0.0;
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let a = img[y0 * w + x0];
    let b = img[y0 * w + x1];
    let c = img[y1 * w + x0];
    let d = img[y1 * w + x1];
    a * (1.0 - fx) * (1.0 - fy)
        + b * fx * (1.0 - fy)
        + c * (1.0 - fx) * fy
        + d * fx * fy
}

// Shared mutable state for the currently-running training job. The server
// writes into it periodically; the HTTP handler for /api/train/status reads it.
#[derive(Serialize, Clone, Default)]
struct TrainingProgress {
    active: bool,
    done: bool,
    config: Option<ModelConfig>,
    epoch: usize,
    total_epochs: usize,
    batch: usize,
    total_batches: usize,
    train_loss: f32,
    train_acc: f32,
    test_acc: f32,
    elapsed_sec: f32,
    error: Option<String>,
}

fn train(
    model: &mut MnistMlp,
    epochs: usize,
    batch_size: usize,
    augment: bool,
    progress: Arc<RwLock<TrainingProgress>>,
) -> Result<f32> {
    use rand::seq::SliceRandom;

    let train = MnistDataset::load(MnistSplit::Train)?;
    let test = MnistDataset::load(MnistSplit::Test)?;
    let train_x = train.images().reshape(&[train.len() as i64, 784]);
    let train_y: Vec<usize> = train.labels().to_vec().iter().map(|&v| v as usize).collect();
    let test_x = test.images().reshape(&[test.len() as i64, 784]);
    let test_y: Vec<usize> = test.labels().to_vec().iter().map(|&v| v as usize).collect();

    let loss_fn = CrossEntropyLoss::new();
    let mut opt = Adam::new(1e-3);
    let n_train = train.len();
    let n_batches = n_train / batch_size;

    let mut rng = rand::thread_rng();
    let mut indices: Vec<usize> = (0..n_train).collect();
    let train_x_data = train_x.to_vec();

    let started = Instant::now();

    {
        let mut p = progress.write().unwrap();
        p.total_epochs = epochs;
        p.total_batches = n_batches;
    }

    let mut last_test_acc = 0.0;

    for epoch in 0..epochs {
        indices.shuffle(&mut rng);
        let mut running_loss = 0.0f32;
        let mut running_correct = 0usize;

        for b in 0..n_batches {
            let batch_idx = &indices[b * batch_size..(b + 1) * batch_size];
            let mut xb = vec![0.0f32; batch_size * 784];
            let mut yb = Vec::with_capacity(batch_size);
            for (i, &idx) in batch_idx.iter().enumerate() {
                let src = idx * 784;
                let raw = &train_x_data[src..src + 784];
                let pixels = if augment && rng.gen::<f32>() < 0.8 {
                    augment_image(raw, &mut rng)
                } else {
                    raw.to_vec()
                };
                xb[i * 784..(i + 1) * 784].copy_from_slice(&pixels);
                yb.push(train_y[idx]);
            }
            let xb = Tensor::from_vec(xb, &[batch_size, 784]);

            graph::enable_grad();
            {
                let mut params = model.parameters_mut();
                opt.zero_grad(&mut params);
            }
            let logits = model.forward(&xb);
            let loss = loss_fn.forward(&logits, &yb);
            loss.backward();
            {
                let mut params = model.parameters_mut();
                opt.step(&mut params);
            }
            graph::disable_grad();

            running_loss += loss.item();
            let preds = logits.argmax(1);
            running_correct += preds.iter().zip(yb.iter()).filter(|(&p, &t)| p == t).count();

            // Don't thrash the RwLock every batch; update every 10.
            if (b + 1) % 10 == 0 || b + 1 == n_batches {
                let mut p = progress.write().unwrap();
                p.epoch = epoch + 1;
                p.batch = b + 1;
                p.train_loss = running_loss / (b + 1) as f32;
                p.train_acc = running_correct as f32 / ((b + 1) * batch_size) as f32;
                p.elapsed_sec = started.elapsed().as_secs_f32();
            }
        }

        let test_acc = evaluate(model, &test_x, &test_y);
        last_test_acc = test_acc;
        println!(
            "[train] epoch {}/{} loss {:.4} train_acc {:.2}% test_acc {:.2}%",
            epoch + 1, epochs,
            running_loss / n_batches as f32,
            100.0 * running_correct as f32 / (n_batches * batch_size) as f32,
            test_acc * 100.0,
        );
        {
            let mut p = progress.write().unwrap();
            p.test_acc = test_acc;
        }
    }

    Ok(last_test_acc)
}

fn evaluate(model: &MnistMlp, images: &Tensor, labels: &[usize]) -> f32 {
    let n = labels.len();
    let chunk = 1000;
    let img = images.to_vec();
    let mut correct = 0usize;
    let mut off = 0;
    while off < n {
        let this = (n - off).min(chunk);
        let xb = Tensor::from_vec(img[off * 784..(off + this) * 784].to_vec(), &[this, 784]);
        let logits = model.forward(&xb);
        let preds = logits.argmax(1);
        for (i, &p) in preds.iter().enumerate() {
            if p == labels[off + i] { correct += 1; }
        }
        off += this;
    }
    correct as f32 / n as f32
}

struct AppState {
    model: RwLock<MnistMlp>,
    config: RwLock<ModelConfig>,
    training: RwLock<TrainingProgress>,
    models_dir: PathBuf,
}

#[derive(Serialize)]
struct LayerInfo {
    index: usize,
    name: String,
    kind: String,
    in_features: usize,
    out_features: usize,
}

#[derive(Serialize)]
struct ArchitectureResponse {
    layers: Vec<LayerInfo>,
    input_shape: [usize; 2],
    hidden_sizes: Vec<usize>,
    activation: &'static str,
    test_accuracy: f32,
    total_parameters: usize,
}

#[derive(Deserialize)]
struct PredictRequest {
    pixels: Vec<f32>,
}

#[derive(Serialize)]
struct PredictResponse {
    input: Vec<f32>,
    hidden: Vec<f32>,
    logits: Vec<f32>,
    probabilities: Vec<f32>,
    prediction: usize,
    confidence: f32,
}

#[derive(Serialize)]
struct WeightsResponse {
    layer: usize,
    shape: Vec<usize>,
    data: Vec<f32>,
    min: f32,
    max: f32,
}

#[derive(Deserialize)]
struct TrainRequest {
    hidden_sizes: Vec<usize>,
    activation: ActivationKind,
    #[serde(default = "default_epochs")]
    epochs: usize,
    #[serde(default = "default_augment")]
    augment: bool,
}
fn default_epochs() -> usize { 8 }
fn default_augment() -> bool { true }

#[derive(Serialize)]
struct TrainResponse {
    accepted: bool,
    message: Option<String>,
}

async fn architecture(State(state): State<Arc<AppState>>) -> Json<ArchitectureResponse> {
    let cfg = state.config.read().unwrap().clone();
    let model = state.model.read().unwrap();

    let mut layers = Vec::new();
    let mut prev = 784;
    let mut total_parameters = 0usize;
    for (i, h) in cfg.hidden_sizes.iter().enumerate() {
        let kind = format!("Linear+{}", cfg.activation.label());
        layers.push(LayerInfo {
            index: i,
            name: format!("fc{}", i + 1),
            kind,
            in_features: prev,
            out_features: *h,
        });
        prev = *h;
    }
    layers.push(LayerInfo {
        index: cfg.hidden_sizes.len(),
        name: format!("fc{}", cfg.hidden_sizes.len() + 1),
        kind: "Linear".to_string(),
        in_features: prev,
        out_features: 10,
    });
    for layer in &model.layers {
        total_parameters += layer.weight.numel()
            + layer.bias.as_ref().map(|b| b.numel()).unwrap_or(0);
    }

    Json(ArchitectureResponse {
        layers,
        input_shape: [28, 28],
        hidden_sizes: cfg.hidden_sizes,
        activation: cfg.activation.label(),
        test_accuracy: cfg.test_accuracy,
        total_parameters,
    })
}

async fn predict(
    State(state): State<Arc<AppState>>,
    Json(req): Json<PredictRequest>,
) -> Result<Json<PredictResponse>, (StatusCode, String)> {
    if req.pixels.len() != 784 {
        return Err((StatusCode::BAD_REQUEST, format!("expected 784 pixels, got {}", req.pixels.len())));
    }
    let x = Tensor::from_vec(req.pixels.clone(), &[1, 784]);
    let model = state.model.read().unwrap();
    let (logits, hidden) = model.forward_with_hidden(&x);
    drop(model);

    let logits_v = logits.to_vec();
    let probs = logits.softmax().to_vec();
    let mut best = 0usize;
    let mut best_p = probs[0];
    for (i, &p) in probs.iter().enumerate() {
        if p > best_p { best_p = p; best = i; }
    }

    Ok(Json(PredictResponse {
        input: req.pixels,
        hidden: hidden.to_vec(),
        logits: logits_v,
        probabilities: probs,
        prediction: best,
        confidence: best_p,
    }))
}

async fn weights(
    State(state): State<Arc<AppState>>,
    Path(layer): Path<usize>,
) -> Result<Json<WeightsResponse>, (StatusCode, String)> {
    let model = state.model.read().unwrap();
    if layer >= model.layers.len() {
        return Err((StatusCode::NOT_FOUND, format!("no layer {}", layer)));
    }
    let w = model.layers[layer].weight.to_vec();
    let shape = model.layers[layer].weight.shape().to_vec();
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in &w {
        if v < lo { lo = v; }
        if v > hi { hi = v; }
    }
    Ok(Json(WeightsResponse { layer, shape, data: w, min: lo, max: hi }))
}

async fn train_handler(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TrainRequest>,
) -> Result<Json<TrainResponse>, (StatusCode, String)> {
    // Basic validation so users can't accidentally allocate a 10k-neuron layer.
    if req.hidden_sizes.is_empty() || req.hidden_sizes.len() > 4 {
        return Err((StatusCode::BAD_REQUEST, "need between 1 and 4 hidden layers".into()));
    }
    for &h in &req.hidden_sizes {
        if h < 4 || h > 1024 {
            return Err((StatusCode::BAD_REQUEST, "each hidden layer must be 4..=1024 neurons".into()));
        }
    }
    if req.epochs < 1 || req.epochs > 30 {
        return Err((StatusCode::BAD_REQUEST, "epochs must be 1..=30".into()));
    }

    {
        let progress = state.training.read().unwrap();
        if progress.active {
            return Err((StatusCode::CONFLICT, "a training job is already running".into()));
        }
    }

    let new_cfg = ModelConfig {
        hidden_sizes: req.hidden_sizes.clone(),
        activation: req.activation,
        test_accuracy: 0.0,
    };

    // Kick off training on a blocking thread so the axum runtime stays responsive.
    let state_for_task = Arc::clone(&state);
    let new_cfg_for_task = new_cfg.clone();
    let epochs = req.epochs;
    let augment = req.augment;

    {
        let mut progress = state.training.write().unwrap();
        *progress = TrainingProgress {
            active: true,
            done: false,
            config: Some(new_cfg.clone()),
            ..Default::default()
        };
    }

    tokio::task::spawn_blocking(move || {
        let progress_handle = Arc::new(RwLock::new(TrainingProgress {
            active: true,
            done: false,
            config: Some(new_cfg_for_task.clone()),
            total_epochs: epochs,
            ..Default::default()
        }));

        // Tee progress into the shared state so the HTTP handler can read it.
        let state_handle = Arc::clone(&state_for_task);
        let progress_mirror = Arc::clone(&progress_handle);
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(std::time::Duration::from_millis(250));
                let snap = progress_mirror.read().unwrap().clone();
                let mut shared = state_handle.training.write().unwrap();
                *shared = snap.clone();
                if snap.done { break; }
            }
        });

        // Training happens on a fresh model; the serving model keeps working
        // with the old weights the whole time.
        let mut new_model = MnistMlp::from_config(&new_cfg_for_task);
        let result = train(&mut new_model, epochs, 128, augment, Arc::clone(&progress_handle));

        match result {
            Ok(test_acc) => {
                // Swap the serving model and persist.
                {
                    let mut slot = state_for_task.model.write().unwrap();
                    *slot = new_model;
                }
                {
                    let mut cfg = state_for_task.config.write().unwrap();
                    *cfg = ModelConfig {
                        test_accuracy: test_acc,
                        ..new_cfg_for_task.clone()
                    };
                }
                let ckpt = state_for_task.models_dir.join("mnist.fdl");
                let meta = state_for_task.models_dir.join("mnist.json");
                let model = state_for_task.model.read().unwrap();
                let _ = model.save(&ckpt);
                let cfg = state_for_task.config.read().unwrap().clone();
                if let Ok(json) = serde_json::to_string_pretty(&cfg) {
                    let _ = std::fs::write(&meta, json);
                }

                let mut p = progress_handle.write().unwrap();
                p.active = false;
                p.done = true;
                p.test_acc = test_acc;
            }
            Err(e) => {
                let mut p = progress_handle.write().unwrap();
                p.active = false;
                p.done = true;
                p.error = Some(format!("{}", e));
            }
        }

        // Final flush into shared state.
        let snap = progress_handle.read().unwrap().clone();
        *state_for_task.training.write().unwrap() = snap;
    });

    Ok(Json(TrainResponse {
        accepted: true,
        message: Some(format!("training {:?} with activation {:?}", new_cfg.hidden_sizes, new_cfg.activation)),
    }))
}

async fn train_status(State(state): State<Arc<AppState>>) -> Json<TrainingProgress> {
    Json(state.training.read().unwrap().clone())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,tower_http=warn".into()),
        )
        .init();

    manual_seed(42);

    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let static_dir = root.join("static");
    let models_dir = root.join("models");
    std::fs::create_dir_all(&models_dir).ok();

    // Try to load a previous config + checkpoint; fall back to default if anything
    // mismatches.
    let meta_path = models_dir.join("mnist.json");
    let ckpt_path = models_dir.join("mnist.fdl");

    let mut config: ModelConfig = std::fs::read_to_string(&meta_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();

    let mut model = MnistMlp::from_config(&config);

    let loaded = if ckpt_path.exists() {
        match model.try_load(&ckpt_path) {
            Ok(_) => { println!("[main] loaded {} + {}", ckpt_path.display(), meta_path.display()); true }
            Err(e) => { println!("[main] could not load checkpoint: {}", e); false }
        }
    } else { false };

    if !loaded {
        println!("[main] training default model ({:?}, {:?})", config.hidden_sizes, config.activation);
        let dummy = Arc::new(RwLock::new(TrainingProgress::default()));
        let acc = train(&mut model, 8, 128, true, dummy)?;
        config.test_accuracy = acc;
        let _ = model.save(&ckpt_path);
        if let Ok(json) = serde_json::to_string_pretty(&config) {
            let _ = std::fs::write(&meta_path, json);
        }
    }

    let state = Arc::new(AppState {
        model: RwLock::new(model),
        config: RwLock::new(config),
        training: RwLock::new(TrainingProgress::default()),
        models_dir,
    });

    let static_service = ServeDir::new(&static_dir).append_index_html_on_directories(true);
    println!("[main] serving static files from {}", static_dir.display());

    let app = Router::new()
        .route("/api/architecture", get(architecture))
        .route("/api/predict", post(predict))
        .route("/api/weights/:layer", get(weights))
        .route("/api/train", post(train_handler))
        .route("/api/train/status", get(train_status))
        .fallback_service(static_service)
        .layer(CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    let addr = "127.0.0.1:3000";
    let listener = tokio::net::TcpListener::bind(addr).await?;
    println!("[main] serving http://{}", addr);
    axum::serve(listener, app).await?;

    Ok(())
}
