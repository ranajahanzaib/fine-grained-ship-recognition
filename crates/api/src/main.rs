use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State},
    http::StatusCode,
    routing::{get, post},
};
use ndarray::Array4;
use ort::{session::Session, value::TensorRef};
use serde::{Deserialize, Serialize};
use std::{
    env,
    net::SocketAddr,
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
};

#[derive(Clone)]
struct AppState(Vec<Arc<Mutex<Engine>>>);

struct Engine {
    session: Session,
    side: usize,
    model_id: Option<String>,
    model_version: Option<String>,
    class_ids: Vec<i64>,
    temperature: f64,
    open_set: Option<OpenSetContract>,
    output_names: Vec<String>,
    hierarchy: Option<HierarchyContract>,
    task: String,
}

#[derive(Deserialize)]
struct Contract {
    contract_version: String,
    #[serde(default)]
    model_id: Option<String>,
    #[serde(default)]
    model_version: Option<String>,
    task: String,
    input: InputContract,
    #[serde(default)]
    output: Option<OutputContract>,
    #[serde(default)]
    outputs: Option<HierarchyContract>,
    artifacts: ArtifactContract,
    #[serde(default)]
    open_set: Option<OpenSetContract>,
}
#[derive(Deserialize)]
struct InputContract {
    shape: Vec<Option<usize>>,
    name: String,
    range: Vec<f32>,
}
#[derive(Clone, Deserialize)]
struct OutputContract {
    name: String,
    class_ids: Vec<i64>,
    calibration_temperature: f64,
}
#[derive(Clone, Deserialize)]
struct HierarchySubcategoryContract {
    name: String,
    #[serde(default)]
    head_structure: String,
    class_ids: Vec<String>,
    parent_indices: Vec<usize>,
    calibration_temperature: f64,
    #[serde(default)]
    parent_temperatures: Vec<f64>,
    #[serde(default)]
    min_confidence: f64,
}
#[derive(Clone, Deserialize)]
struct HierarchyContract {
    object: OutputContract,
    category: OutputContract,
    subcategory: HierarchySubcategoryContract,
}
#[derive(Deserialize)]
struct ArtifactContract {
    model: String,
    model_sha256: String,
}
#[derive(Deserialize)]
struct OpenSetContract {
    method: String,
    threshold: f64,
    score_direction: String,
}

#[derive(Clone, Deserialize)]
struct PredictRequest {
    /// Row-major normalized intensity pixels in [0, 1], exactly side * side values.
    pixels: Vec<f32>,
    #[serde(default)]
    model_id: Option<String>,
}
#[derive(Deserialize)]
struct BatchPredictRequest {
    images: Vec<PredictRequest>,
}
#[derive(Serialize)]
struct BatchPrediction {
    predictions: Vec<Prediction>,
}

fn validate_batch(images: &[PredictRequest], side: usize) -> Result<(), String> {
    const MAX_IMAGES: usize = 16;
    const MAX_PIXELS: usize = 1024 * 1024;
    if images.is_empty() || images.len() > MAX_IMAGES {
        return Err(format!(
            "images must contain between 1 and {MAX_IMAGES} items"
        ));
    }
    let image_pixels = side
        .checked_mul(side)
        .ok_or_else(|| "model input dimensions overflow".to_string())?;
    let total_pixels = images
        .len()
        .checked_mul(image_pixels)
        .ok_or_else(|| "batch pixel count overflow".to_string())?;
    if total_pixels > MAX_PIXELS {
        return Err(format!("batch exceeds the {MAX_PIXELS}-pixel limit"));
    }
    for (index, image) in images.iter().enumerate() {
        if image.pixels.len() != image_pixels
            || image
                .pixels
                .iter()
                .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
        {
            return Err(format!(
                "images[{index}].pixels must contain {image_pixels} finite normalized values in [0, 1]"
            ));
        }
    }
    Ok(())
}
#[derive(Serialize)]
struct Prediction {
    class_id: i64,
    probabilities: Vec<ClassProbability>,
    open_set_score: Option<f64>,
    open_set_method: Option<String>,
    open_set_threshold: Option<f64>,
    model_id: Option<String>,
    model_version: Option<String>,
    predicted_status: String,
    hierarchy: Option<HierarchyPrediction>,
    contract_version: &'static str,
}
#[derive(Serialize)]
struct HierarchyPrediction {
    object_status: String,
    category_id: i64,
    category_probabilities: Vec<ClassProbability>,
    subcategory_id: Option<String>,
    subcategory_probability: Option<f64>,
    subcategory_probabilities: Vec<NamedProbability>,
    min_subcategory_confidence: f64,
    resolution: String,
}
#[derive(Serialize)]
struct NamedProbability {
    class_id: String,
    probability: f64,
}
#[derive(Clone, Serialize)]
struct ClassProbability {
    class_id: i64,
    probability: f64,
}
#[derive(Serialize)]
struct Health {
    status: &'static str,
    service: &'static str,
    contract_version: &'static str,
    model_available: bool,
}
#[derive(Serialize)]
struct ModelInfo {
    model_id: Option<String>,
    model_version: Option<String>,
    task: String,
    contract_version: &'static str,
    input_shape: Vec<usize>,
    supported_classes: Vec<i64>,
    open_set_method: Option<String>,
}
#[derive(Serialize)]
struct ApiError {
    error: String,
}

fn calibrated_probabilities(
    logits: &[f32],
    class_ids: &[i64],
    temperature: f64,
) -> Option<Vec<ClassProbability>> {
    if logits.len() != class_ids.len()
        || logits.is_empty()
        || !temperature.is_finite()
        || temperature <= 0.0
        || logits.iter().any(|value| !value.is_finite())
    {
        return None;
    }
    let values = softmax_values(logits, temperature)?;
    Some(
        class_ids
            .iter()
            .zip(values)
            .map(|(id, probability)| ClassProbability {
                class_id: *id,
                probability,
            })
            .collect(),
    )
}

fn compute_open_set_score(
    logits: &[f32],
    probabilities: &[ClassProbability],
    method: &str,
    temperature: f64,
) -> Option<f64> {
    if logits.is_empty()
        || logits.len() != probabilities.len()
        || !temperature.is_finite()
        || temperature <= 0.0
        || logits.iter().any(|value| !value.is_finite())
    {
        return None;
    }
    let score = match method {
        "max_softmax" => {
            1.0 - probabilities
                .iter()
                .map(|item| item.probability)
                .fold(0.0, f64::max)
        }
        "max_logit" => -(logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64),
        "entropy" => probabilities
            .iter()
            .map(|item| {
                if item.probability > 0.0 {
                    -item.probability * item.probability.ln()
                } else {
                    0.0
                }
            })
            .sum(),
        "energy" => {
            let scaled: Vec<f64> = logits
                .iter()
                .map(|value| *value as f64 / temperature)
                .collect();
            let maximum = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let log_sum_exp = maximum
                + scaled
                    .iter()
                    .map(|value| (value - maximum).exp())
                    .sum::<f64>()
                    .ln();
            -temperature * log_sum_exp
        }
        _ => return None,
    };
    score.is_finite().then_some(score)
}

fn softmax_values(logits: &[f32], temperature: f64) -> Option<Vec<f64>> {
    if logits.is_empty()
        || !temperature.is_finite()
        || temperature <= 0.0
        || logits.iter().any(|value| !value.is_finite())
    {
        return None;
    }
    let scaled: Vec<f64> = logits
        .iter()
        .map(|value| *value as f64 / temperature)
        .collect();
    let maximum = scaled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp: Vec<f64> = scaled.iter().map(|value| (value - maximum).exp()).collect();
    let total: f64 = exp.iter().sum();
    Some(exp.into_iter().map(|value| value / total).collect())
}

fn taxonomy_child(
    category_index: usize,
    probabilities: &[f64],
    parents: &[usize],
) -> Option<(usize, f64)> {
    if probabilities.len() != parents.len() || probabilities.iter().any(|value| !value.is_finite())
    {
        return None;
    }
    let compatible_sum: f64 = probabilities
        .iter()
        .zip(parents)
        .filter(|(_, parent)| **parent == category_index)
        .map(|(probability, _)| probability)
        .sum();
    if !compatible_sum.is_finite() || compatible_sum <= 0.0 {
        return None;
    }
    parents
        .iter()
        .enumerate()
        .filter(|(_, parent)| **parent == category_index)
        .max_by(|(left, _), (right, _)| probabilities[*left].total_cmp(&probabilities[*right]))
        .map(|(index, _)| (index, probabilities[index] / compatible_sum))
}

fn parent_conditioned_probabilities(
    category_probabilities: &[ClassProbability],
    logits: &[f32],
    parents: &[usize],
    temperatures: &[f64],
    fallback_temperature: f64,
) -> Option<Vec<f64>> {
    if logits.len() != parents.len() || category_probabilities.is_empty() {
        return None;
    }
    if temperatures.is_empty() {
        let probabilities = softmax_values(logits, fallback_temperature)?;
        return Some(probabilities.into_iter().map(|value| value).collect());
    }
    if temperatures.len() != category_probabilities.len()
        || temperatures
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        || parents.iter().any(|parent| *parent >= temperatures.len())
    {
        return None;
    }
    let mut joint = vec![0.0; logits.len()];
    for (parent, category) in category_probabilities.iter().enumerate() {
        let indices: Vec<usize> = parents
            .iter()
            .enumerate()
            .filter_map(|(index, mapped)| (*mapped == parent).then_some(index))
            .collect();
        if indices.is_empty() {
            return None;
        }
        let parent_logits: Vec<f32> = indices.iter().map(|index| logits[*index]).collect();
        let conditional = softmax_values(&parent_logits, temperatures[parent])?;
        for (index, probability) in indices.into_iter().zip(conditional) {
            joint[index] = probability * category.probability;
        }
    }
    Some(joint)
}

fn sha256(path: &std::path::Path) -> Result<String, String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 65536];
    loop {
        let count = file.read(&mut buffer).map_err(|e| e.to_string())?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}
use sha2::{Digest, Sha256};
static ORT_ENV: OnceLock<ort::environment::Environment> = OnceLock::new();

fn load_engine(contract_path: PathBuf) -> Result<Engine, String> {
    let bytes = std::fs::read(&contract_path).map_err(|e| format!("read contract: {e}"))?;
    let contract: Contract =
        serde_json::from_slice(&bytes).map_err(|e| format!("parse contract: {e}"))?;
    if contract.contract_version != "1.0.0"
        || !matches!(
            contract.task.as_str(),
            "flat-classification" | "hierarchical-classification"
        )
    {
        return Err("unsupported model contract version or task".into());
    }
    if contract.input.shape.len() != 4
        || contract.input.shape[1] != Some(1)
        || contract.input.shape[2].is_none()
        || contract.input.shape[2] != contract.input.shape[3]
    {
        return Err("model input must be [batch, 1, side, side]".into());
    }
    let side = contract.input.shape[2].unwrap();
    if side == 0
        || side > 1024
        || contract.input.range != [0.0, 1.0]
        || contract.input.name.is_empty()
    {
        return Err("invalid model input, classes, or calibration metadata".into());
    }
    let (class_ids, temperature, output_names, hierarchy) = match contract.task.as_str() {
        "flat-classification" => {
            let output = contract
                .output
                .ok_or("flat model contract requires output")?;
            if contract.outputs.is_some()
                || output.name.is_empty()
                || output.class_ids.is_empty()
                || !output.calibration_temperature.is_finite()
                || output.calibration_temperature <= 0.0
            {
                return Err("invalid flat model output contract".into());
            }
            if output
                .class_ids
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != output.class_ids.len()
            {
                return Err("model class IDs must be unique".into());
            }
            (
                output.class_ids,
                output.calibration_temperature,
                vec![output.name],
                None,
            )
        }
        "hierarchical-classification" => {
            let outputs = contract
                .outputs
                .ok_or("hierarchical model contract requires outputs")?;
            if contract.output.is_some() || contract.open_set.is_some() {
                return Err(
                    "hierarchical contract cannot include flat output or open-set metadata".into(),
                );
            }
            let names = vec![
                outputs.object.name.clone(),
                outputs.category.name.clone(),
                outputs.subcategory.name.clone(),
            ];
            if names.iter().any(String::is_empty)
                || names
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    != 3
            {
                return Err("hierarchical output names must be non-empty and unique".into());
            }
            let categories = &outputs.category.class_ids;
            let objects = &outputs.object.class_ids;
            let children = &outputs.subcategory.class_ids;
            let parents = &outputs.subcategory.parent_indices;
            if objects != &[0, 1]
                || categories.is_empty()
                || children.is_empty()
                || children.len() != parents.len()
                || categories
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    != categories.len()
                || children
                    .iter()
                    .collect::<std::collections::BTreeSet<_>>()
                    .len()
                    != children.len()
                || parents.iter().any(|parent| *parent >= categories.len())
                || children.iter().zip(parents).any(|(child, parent)| {
                    child
                        .split_once(':')
                        .is_none_or(|(source_parent, source_child)| {
                            source_parent != categories[*parent].to_string()
                                || source_child.is_empty()
                        })
                })
                || outputs.object.calibration_temperature <= 0.0
                || outputs.category.calibration_temperature <= 0.0
                || outputs.subcategory.calibration_temperature <= 0.0
                || !["", "global-v1", "parent-conditioned-v1"]
                    .contains(&outputs.subcategory.head_structure.as_str())
                || (outputs.subcategory.head_structure == "parent-conditioned-v1"
                    && outputs.subcategory.parent_temperatures.len() != categories.len())
                || (outputs.subcategory.head_structure == "global-v1"
                    && !outputs.subcategory.parent_temperatures.is_empty())
                || !outputs.subcategory.min_confidence.is_finite()
                || !(0.0..=1.0).contains(&outputs.subcategory.min_confidence)
                || !outputs.object.calibration_temperature.is_finite()
                || !outputs.category.calibration_temperature.is_finite()
                || !outputs.subcategory.calibration_temperature.is_finite()
                || (!outputs.subcategory.parent_temperatures.is_empty()
                    && (outputs.subcategory.parent_temperatures.len() != categories.len()
                        || outputs
                            .subcategory
                            .parent_temperatures
                            .iter()
                            .any(|value| !value.is_finite() || *value <= 0.0)))
            {
                return Err("invalid hierarchical class mapping or calibration".into());
            }
            let primary = categories.clone();
            (primary, 1.0, names, Some(outputs))
        }
        _ => unreachable!(),
    };
    if contract.open_set.as_ref().is_some_and(|v| {
        !["max_softmax", "max_logit", "entropy", "energy"].contains(&v.method.as_str())
            || v.score_direction != "higher_is_unknown"
            || !v.threshold.is_finite()
    }) {
        return Err("invalid open-set contract".into());
    }
    let contract_dir = contract_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .canonicalize()
        .map_err(|e| e.to_string())?;
    let relative_model = PathBuf::from(&contract.artifacts.model);
    if relative_model
        .components()
        .any(|part| !matches!(part, std::path::Component::Normal(_)))
    {
        return Err("model artifact path must remain within the contract directory".into());
    }
    let model_path = contract_dir
        .join(relative_model)
        .canonicalize()
        .map_err(|e| e.to_string())?;
    if !model_path.starts_with(&contract_dir) {
        return Err("model artifact path escapes the contract directory".into());
    }
    if sha256(&model_path)?.to_lowercase() != contract.artifacts.model_sha256.to_lowercase() {
        return Err("ONNX model checksum does not match model contract".into());
    }
    let environment = ORT_ENV.get_or_init(|| ort::init().build().expect("initialize ONNX Runtime"));
    let session = Session::builder(environment)
        .map_err(|e| e.to_string())?
        .commit_from_file(model_path)
        .map_err(|e| format!("load ONNX model: {e}"))?;
    if session.inputs().len() != 1
        || session.inputs()[0].name() != contract.input.name
        || session.outputs().len() != output_names.len()
        || session
            .outputs()
            .iter()
            .zip(&output_names)
            .any(|(output, name)| output.name() != name)
    {
        return Err("ONNX input/output names do not match the model contract".into());
    }
    Ok(Engine {
        session,
        side,
        model_id: contract.model_id,
        model_version: contract.model_version,
        class_ids,
        temperature,
        open_set: contract.open_set,
        output_names,
        hierarchy,
        task: contract.task,
    })
}

async fn health(State(state): State<AppState>) -> Json<Health> {
    Json(Health {
        status: "ok",
        service: "sar-vessel-api",
        contract_version: "1.0.0",
        model_available: !state.0.is_empty(),
    })
}

async fn openapi() -> (
    [(axum::http::header::HeaderName, &'static str); 1],
    &'static str,
) {
    (
        [(axum::http::header::CONTENT_TYPE, "application/json")],
        include_str!("../../../openapi.json"),
    )
}

async fn current_model(
    State(state): State<AppState>,
) -> Result<Json<ModelInfo>, (StatusCode, Json<ApiError>)> {
    let Some(engine) = state.0.first() else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ApiError {
                error: "no model contract configured".into(),
            }),
        ));
    };
    let engine = engine.lock().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ApiError {
                error: "inference session lock poisoned".into(),
            }),
        )
    })?;
    Ok(Json(ModelInfo {
        model_id: engine.model_id.clone(),
        model_version: engine.model_version.clone(),
        task: engine.task.clone(),
        contract_version: "1.0.0",
        input_shape: vec![1, engine.side, engine.side],
        supported_classes: engine.class_ids.clone(),
        open_set_method: engine.open_set.as_ref().map(|config| config.method.clone()),
    }))
}

async fn list_models(
    State(state): State<AppState>,
) -> Result<Json<Vec<ModelInfo>>, (StatusCode, Json<ApiError>)> {
    let mut models = Vec::with_capacity(state.0.len());
    for engine in &state.0 {
        let engine = engine.lock().map_err(|_| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ApiError {
                    error: "inference session lock poisoned".into(),
                }),
            )
        })?;
        models.push(model_info(&engine));
    }
    Ok(Json(models))
}

fn model_info(engine: &Engine) -> ModelInfo {
    ModelInfo {
        model_id: engine.model_id.clone(),
        model_version: engine.model_version.clone(),
        task: engine.task.clone(),
        contract_version: "1.0.0",
        input_shape: vec![1, engine.side, engine.side],
        supported_classes: engine.class_ids.clone(),
        open_set_method: engine.open_set.as_ref().map(|config| config.method.clone()),
    }
}

fn select_engine(
    state: &AppState,
    model_id: Option<&str>,
) -> Result<Arc<Mutex<Engine>>, (StatusCode, Json<ApiError>)> {
    if state.0.is_empty() {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(ApiError {
                error: "no model contract configured".into(),
            }),
        ));
    }
    match model_id {
        None => Ok(state.0[0].clone()),
        Some(id) => state
            .0
            .iter()
            .find(|engine| {
                engine
                    .lock()
                    .is_ok_and(|engine| engine.model_id.as_deref() == Some(id))
            })
            .cloned()
            .ok_or_else(|| {
                (
                    StatusCode::NOT_FOUND,
                    Json(ApiError {
                        error: format!("unknown model_id: {id}"),
                    }),
                )
            }),
    }
}

async fn predict(
    State(state): State<AppState>,
    Json(request): Json<PredictRequest>,
) -> Result<Json<Prediction>, (StatusCode, Json<ApiError>)> {
    let engine = select_engine(&state, request.model_id.as_deref())?;
    let mut engine = engine.lock().map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ApiError {
                error: "inference session lock poisoned".into(),
            }),
        )
    })?;
    let expected = engine.side * engine.side;
    if request.pixels.len() != expected
        || request
            .pixels
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
    {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ApiError {
                error: format!("pixels must contain {expected} finite normalized values in [0, 1]"),
            }),
        ));
    }
    let input =
        Array4::from_shape_vec((1, 1, engine.side, engine.side), request.pixels).map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                Json(ApiError {
                    error: e.to_string(),
                }),
            )
        })?;
    let class_ids = engine.class_ids.clone();
    let temperature = engine.temperature;
    let hierarchy = engine.hierarchy.clone();
    let outputs = engine
        .session
        .run(ort::inputs![TensorRef::from_array_view(&input).map_err(
            |e| (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ApiError {
                    error: e.to_string()
                })
            )
        )?])
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ApiError {
                    error: format!("ONNX inference failed: {e}"),
                }),
            )
        })?;
    let output_values: Vec<(Vec<i64>, Vec<f32>)> = outputs
        .iter()
        .map(|(_, output)| {
            let (shape, values) = output.try_extract_tensor::<f32>().map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ApiError {
                        error: e.to_string(),
                    }),
                )
            })?;
            Ok((shape.to_vec(), values.to_vec()))
        })
        .collect::<Result<_, (StatusCode, Json<ApiError>)>>()?;
    drop(outputs);
    if output_values.len() != engine.output_names.len() {
        return Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ApiError {
                error: "model output count violates the contract".into(),
            }),
        ));
    }
    let (class_id, probabilities, hierarchy_prediction, open_set_score) = if let Some(config) =
        hierarchy
    {
        let (object_shape, object_logits) = &output_values[0];
        let (category_shape, category_logits) = &output_values[1];
        let (subcategory_shape, subcategory_logits) = &output_values[2];
        if object_shape.as_slice() != [1, config.object.class_ids.len() as i64]
            || category_shape.as_slice() != [1, config.category.class_ids.len() as i64]
            || subcategory_shape.as_slice() != [1, config.subcategory.class_ids.len() as i64]
        {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ApiError {
                    error: "hierarchical output shape violates the contract".into(),
                }),
            ));
        }
        let object_values = softmax_values(object_logits, config.object.calibration_temperature)
            .ok_or_else(|| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ApiError {
                        error: "invalid object logits or temperature".into(),
                    }),
                )
            })?;
        let category_probs = calibrated_probabilities(
            category_logits,
            &config.category.class_ids,
            config.category.calibration_temperature,
        )
        .ok_or_else(|| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ApiError {
                    error: "invalid category logits or temperature".into(),
                }),
            )
        })?;
        let sub_values = parent_conditioned_probabilities(
            &category_probs,
            subcategory_logits,
            &config.subcategory.parent_indices,
            &config.subcategory.parent_temperatures,
            config.subcategory.calibration_temperature,
        )
        .ok_or_else(|| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ApiError {
                    error: "invalid subcategory logits or temperature".into(),
                }),
            )
        })?;
        let category_index = category_probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.probability.total_cmp(&b.1.probability))
            .map(|(index, _)| index)
            .expect("validated non-empty category classes");
        let selected = taxonomy_child(
            category_index,
            &sub_values,
            &config.subcategory.parent_indices,
        );
        let named: Vec<NamedProbability> = config
            .subcategory
            .class_ids
            .iter()
            .zip(&sub_values)
            .map(|(id, probability)| NamedProbability {
                class_id: id.clone(),
                probability: *probability,
            })
            .collect();
        let accepted_subcategory =
            selected.filter(|(_, confidence)| *confidence >= config.subcategory.min_confidence);
        let predicted_subcategory = accepted_subcategory
            .map(|(index, confidence)| (config.subcategory.class_ids[index].clone(), confidence));
        let category_id = category_probs[category_index].class_id;
        let object_status = if object_values[1] >= object_values[0] {
            "ship"
        } else {
            "non_ship"
        }
        .to_string();
        let hierarchy_value = HierarchyPrediction {
            object_status,
            category_id,
            category_probabilities: category_probs.clone(),
            subcategory_id: predicted_subcategory.as_ref().map(|value| value.0.clone()),
            subcategory_probability: predicted_subcategory.map(|value| value.1),
            subcategory_probabilities: named,
            min_subcategory_confidence: config.subcategory.min_confidence,
            resolution: if accepted_subcategory.is_some() {
                "subcategory"
            } else {
                "category"
            }
            .into(),
        };
        (category_id, category_probs, Some(hierarchy_value), None)
    } else {
        let (shape, logits) = &output_values[0];
        if shape.as_slice() != [1, class_ids.len() as i64] || logits.iter().any(|v| !v.is_finite())
        {
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(ApiError {
                    error: "model output shape or values violate the contract".into(),
                }),
            ));
        }
        let probabilities =
            calibrated_probabilities(logits, &class_ids, temperature).ok_or_else(|| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ApiError {
                        error: "invalid logits or calibration parameters".into(),
                    }),
                )
            })?;
        let class_id = probabilities
            .iter()
            .max_by(|a, b| a.probability.total_cmp(&b.probability))
            .expect("contract requires classes")
            .class_id;
        let score = if let Some(config) = &engine.open_set {
            Some(
                compute_open_set_score(logits, &probabilities, &config.method, temperature)
                    .ok_or_else(|| {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(ApiError {
                                error: "unable to compute configured open-set score".into(),
                            }),
                        )
                    })?,
            )
        } else {
            None
        };
        (class_id, probabilities, None, score)
    };
    let predicted_status = match (&engine.open_set, open_set_score) {
        (Some(config), Some(score)) if score > config.threshold => "unknown".to_string(),
        (Some(_), Some(_)) => "known".to_string(),
        _ if hierarchy_prediction.is_some() => "hierarchical_prediction".to_string(),
        _ => "closed_set_prediction".to_string(),
    };
    let open_set_method = engine.open_set.as_ref().map(|config| config.method.clone());
    let open_set_threshold = engine.open_set.as_ref().map(|config| config.threshold);
    let model_id = engine.model_id.clone();
    let model_version = engine.model_version.clone();
    Ok(Json(Prediction {
        class_id,
        probabilities,
        open_set_score,
        open_set_method,
        open_set_threshold,
        model_id,
        model_version,
        predicted_status,
        hierarchy: hierarchy_prediction,
        contract_version: "1.0.0",
    }))
}

async fn predict_batch(
    State(state): State<AppState>,
    Json(request): Json<BatchPredictRequest>,
) -> Result<Json<BatchPrediction>, (StatusCode, Json<ApiError>)> {
    if request.images.is_empty() || request.images.len() > 16 {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ApiError {
                error: "images must contain between 1 and 16 items".into(),
            }),
        ));
    }
    let mut total_pixels = 0usize;
    for (index, image) in request.images.iter().enumerate() {
        let engine = select_engine(&state, image.model_id.as_deref())?;
        let side = engine
            .lock()
            .map_err(|_| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(ApiError {
                        error: "inference session lock poisoned".into(),
                    }),
                )
            })?
            .side;
        validate_batch(std::slice::from_ref(image), side).map_err(|error| {
            (
                StatusCode::BAD_REQUEST,
                Json(ApiError {
                    error: format!("images[{index}]: {}", error.replace("images[0].", "")),
                }),
            )
        })?;
        total_pixels = total_pixels
            .checked_add(side.checked_mul(side).ok_or_else(|| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(ApiError {
                        error: "model input dimensions overflow".into(),
                    }),
                )
            })?)
            .ok_or_else(|| {
                (
                    StatusCode::BAD_REQUEST,
                    Json(ApiError {
                        error: "batch pixel count overflow".into(),
                    }),
                )
            })?;
        if total_pixels > 1024 * 1024 {
            return Err((
                StatusCode::BAD_REQUEST,
                Json(ApiError {
                    error: "batch exceeds the 1,048,576-pixel limit".into(),
                }),
            ));
        }
    }
    let mut predictions = Vec::with_capacity(request.images.len());
    for image in request.images {
        predictions.push(predict(State(state.clone()), Json(image)).await?.0);
    }
    Ok(Json(BatchPrediction { predictions }))
}

#[cfg(test)]
mod tests {
    use super::{
        ClassProbability, PredictRequest, calibrated_probabilities, compute_open_set_score,
        parent_conditioned_probabilities, taxonomy_child, validate_batch,
    };

    #[test]
    fn batch_validation_enforces_item_and_pixel_limits() {
        let one = || PredictRequest {
            pixels: vec![0.5; 4],
            model_id: None,
        };
        assert!(validate_batch(&[], 2).is_err());
        assert!(validate_batch(&vec![one(); 17], 2).is_err());
        assert!(validate_batch(&vec![one(); 2], 1024).is_err());
        assert!(
            validate_batch(
                &[PredictRequest {
                    pixels: vec![f32::NAN; 4],
                    model_id: None
                }],
                2
            )
            .is_err()
        );
        assert!(validate_batch(&[one()], 2).is_ok());
    }

    #[test]
    fn calibrated_probabilities_are_normalized_and_keep_class_order() {
        let values = calibrated_probabilities(&[2.0, 0.0], &[12, 4], 1.0).unwrap();
        assert_eq!(
            values
                .iter()
                .map(|value| value.class_id)
                .collect::<Vec<_>>(),
            vec![12, 4]
        );
        assert!((values.iter().map(|value| value.probability).sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(values[0].probability > values[1].probability);
    }

    #[test]
    fn calibrated_probabilities_reject_invalid_logits_and_temperature() {
        assert!(calibrated_probabilities(&[f32::NAN], &[0], 1.0).is_none());
        assert!(calibrated_probabilities(&[1.0], &[0], 0.0).is_none());
        assert!(calibrated_probabilities(&[1.0], &[0, 1], 1.0).is_none());
    }

    #[test]
    fn hierarchical_child_is_selected_only_from_predicted_parent() {
        assert_eq!(
            taxonomy_child(1, &[0.99, 0.01, 0.8], &[0, 0, 1]),
            Some((2, 1.0))
        );
        assert_eq!(
            taxonomy_child(0, &[0.99, 0.01, 0.8], &[0, 0, 1]),
            Some((0, 0.99))
        );
        assert_eq!(taxonomy_child(2, &[0.1], &[0]), None);
        let sibling_confidence = taxonomy_child(0, &[0.51, 0.49, 0.0], &[0, 0, 1]).unwrap().1;
        assert!(sibling_confidence < 0.6);
    }

    #[test]
    fn parent_conditioned_outputs_form_calibrated_joint_probabilities() {
        let categories = vec![
            ClassProbability {
                class_id: 3,
                probability: 0.7,
            },
            ClassProbability {
                class_id: 8,
                probability: 0.3,
            },
        ];
        let joint = parent_conditioned_probabilities(
            &categories,
            &[2.0, 0.0, 4.0, 4.0],
            &[0, 0, 1, 1],
            &[1.0, 1.0],
            1.0,
        )
        .unwrap();
        assert!((joint.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((joint[0] + joint[1] - 0.7).abs() < 1e-12);
        assert!((joint[2] + joint[3] - 0.3).abs() < 1e-12);
        assert!(
            parent_conditioned_probabilities(&categories, &[1.0, 2.0], &[0, 0], &[1.0, 1.0], 1.0)
                .is_none()
        );
    }

    #[test]
    fn deployed_open_set_scores_match_configured_method_and_direction() {
        let known_logits = [5.0_f32, 1.0];
        let uncertain_logits = [1.0_f32, 1.0];
        let known = calibrated_probabilities(&known_logits, &[0, 1], 1.0).unwrap();
        let uncertain = calibrated_probabilities(&uncertain_logits, &[0, 1], 1.0).unwrap();
        for method in ["max_softmax", "max_logit", "entropy", "energy"] {
            let known_score = compute_open_set_score(&known_logits, &known, method, 1.0).unwrap();
            let uncertain_score =
                compute_open_set_score(&uncertain_logits, &uncertain, method, 1.0).unwrap();
            assert!(uncertain_score > known_score, "{method}");
        }
        assert!(compute_open_set_score(&known_logits, &known, "unknown", 1.0).is_none());
    }
}

#[tokio::main]
async fn main() {
    let paths: Vec<PathBuf> = env::var("MODEL_CONTRACT_PATHS")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .map(|value| env::split_paths(&value).collect())
        .unwrap_or_else(|| {
            env::var("MODEL_CONTRACT_PATH")
                .ok()
                .filter(|path| !path.trim().is_empty())
                .map(|path| vec![PathBuf::from(path)])
                .unwrap_or_default()
        });
    let mut models = Vec::with_capacity(paths.len());
    let mut ids = std::collections::BTreeSet::new();
    for path in paths {
        let engine =
            load_engine(path).unwrap_or_else(|e| panic!("model initialization failed: {e}"));
        if let Some(id) = &engine.model_id {
            if !ids.insert(id.clone()) {
                panic!("model initialization failed: duplicate model_id {id}");
            }
        }
        models.push(Arc::new(Mutex::new(engine)));
    }
    if models.len() > 1
        && models
            .iter()
            .any(|engine| engine.lock().map(|e| e.model_id.is_none()).unwrap_or(true))
    {
        panic!(
            "model initialization failed: every model must define a unique model_id when using MODEL_CONTRACT_PATHS"
        );
    }
    let state = AppState(models);
    let app = Router::new()
        .route("/health", get(health))
        .route("/predict", post(predict))
        .route("/api/v1/health", get(health))
        .route("/api/v1/models/current", get(current_model))
        .route("/api/v1/models", get(list_models))
        .route("/api/v1/inference", post(predict))
        .route("/api/v1/inference/batch", post(predict_batch))
        .route("/api/v1/openapi.json", get(openapi))
        // Apply the body limit to both inference paths; JSON float text is larger than the tensor.
        .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
        .with_state(state);
    let addr: SocketAddr = env::var("API_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:8080".into())
        .parse()
        .expect("valid API_ADDR");
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("bind API listener");
    axum::serve(listener, app).await.expect("serve API");
}
