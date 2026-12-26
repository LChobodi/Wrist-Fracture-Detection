"""
FastAPI backend for Wrist Abnormality & Fracture Detection.

Uses:
1. `mura_wrist_v2.pth`: DenseNet-169 abnormality classifier (384x384 PadToSquare,
   checkpoint-stored threshold, Grad-CAM on `features.denseblock3`).
2. `best.pt`: YOLOv8 fracture bounding-box detector (640px, 8-bit percentile
   normalization, confidence threshold 0.47).
3. Patient symptoms, medical history, and clinical context to generate tailored
   guidance and red-flag alerts.
"""

from __future__ import annotations

import base64
import io
import json
import os
import threading
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageOps
from torchvision import models, transforms
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

DEFAULT_AB_WEIGHTS = Path(
    os.environ.get("MURA_AB_WEIGHTS_PATH", str(BASE_DIR / "mura_wrist_v2.pth"))
)
DEFAULT_FX_WEIGHTS = Path(
    os.environ.get("MURA_FX_WEIGHTS_PATH", str(BASE_DIR / "best.pt"))
)
KNOWLEDGEBASE_PATH = BASE_DIR / "knowledgebase.json"
WRIST_KB_V2_PATH = BASE_DIR / "wrist_kb_v2.json"

def load_knowledgebase() -> dict[str, Any]:
    if not KNOWLEDGEBASE_PATH.exists():
        return {}
    with KNOWLEDGEBASE_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)

def load_wrist_kb_v2() -> list[dict[str, Any]]:
    if not WRIST_KB_V2_PATH.exists():
        return []
    with WRIST_KB_V2_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("rules", []) if isinstance(data, dict) else []

KNOWLEDGEBASE = load_knowledgebase()
WRIST_KB_V2_RULES = load_wrist_kb_v2()

DEFAULT_FX_CONF = 0.47
YOLO_IMG_SIZE = 640
HOT_THRESHOLD = 0.5


class PadToSquare:
    """Pad a PIL image to a square with black borders."""

    def __call__(self, img: Image.Image) -> Image.Image:
        side = max(img.size)
        return ImageOps.pad(img, (side, side), color=0)


def build_eval_transform(ab_size: int) -> transforms.Compose:
    return transforms.Compose([
        PadToSquare(),
        transforms.Resize((ab_size, ab_size)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def to_8bit_rgb(img: Image.Image) -> Image.Image:
    """Normalize image intensities using 0.5-99.5 percentiles to 8-bit RGB."""
    arr = np.asarray(img).astype(np.float32)
    lo, hi = np.percentile(arr, (0.5, 99.5))
    arr = np.clip((arr - lo) / max(hi - lo, 1.0) * 255.0, 0, 255)
    return Image.fromarray(arr.astype(np.uint8)).convert("RGB")


app = FastAPI(
    title="Wrist Abnormality & Fracture Detector",
    version="2.0.0",
)
app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR), check_dir=False),
    name="static",
)


class DualModelManager:
    """Thread-safe holder for DenseNet-169 (abnormality) and YOLOv8 (fracture)."""

    def __init__(self, ab_path: Path, fx_path: Path) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ab_path = ab_path
        self.fx_path = fx_path
        self.ab_model: nn.Module | None = None
        self.ab_threshold: float = 0.075
        self.ab_size: int = 384
        self.eval_tf: transforms.Compose = build_eval_transform(384)
        self.fx_model: YOLO | None = None
        self.ab_error: str | None = None
        self.fx_error: str | None = None
        self._lock = threading.Lock()
        self.try_load_all()

    @staticmethod
    def _build_densenet169() -> nn.Module:
        model = models.densenet169(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
        return model

    def try_load_abnormality(self, path: Path | None = None) -> bool:
        target = path or self.ab_path
        if not target.exists():
            self.ab_model = None
            self.ab_error = f"Abnormality weights not found at '{target}'."
            return False
        try:
            ckpt = torch.load(target, map_location=self.device, weights_only=False)
            if isinstance(ckpt, dict) and "state" in ckpt:
                state = ckpt["state"]
                self.ab_threshold = float(ckpt.get("threshold", 0.075))
                self.ab_size = int(ckpt.get("img_size", 384))
            elif isinstance(ckpt, dict) and "state_dict" in ckpt:
                state = ckpt["state_dict"]
            else:
                state = ckpt
            model = self._build_densenet169()
            model.load_state_dict(state)
            model.to(self.device).eval()
            self.ab_model = model
            self.eval_tf = build_eval_transform(self.ab_size)
            self.ab_path = target
            self.ab_error = None
            return True
        except Exception as exc:
            self.ab_model = None
            self.ab_error = f"Failed to load abnormality model '{target}': {exc}"
            return False

    def try_load_fracture(self, path: Path | None = None) -> bool:
        target = path or self.fx_path
        if not target.exists():
            self.fx_model = None
            self.fx_error = f"Fracture YOLO weights not found at '{target}'."
            return False
        try:
            self.fx_model = YOLO(str(target))
            self.fx_path = target
            self.fx_error = None
            return True
        except Exception as exc:
            self.fx_model = None
            self.fx_error = f"Failed to load fracture model '{target}': {exc}"
            return False

    def try_load_all(self) -> None:
        with self._lock:
            self.try_load_abnormality()
            self.try_load_fracture()

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self.ab_model is not None and self.fx_model is not None,
            "abnormality_loaded": self.ab_model is not None,
            "fracture_loaded": self.fx_model is not None,
            "device": str(self.device),
            "ab_weights_path": str(self.ab_path),
            "fx_weights_path": str(self.fx_path),
            "ab_threshold": self.ab_threshold,
            "ab_img_size": self.ab_size,
            "fx_default_conf": DEFAULT_FX_CONF,
            "architecture": "DenseNet-169 (mura_wrist_v2.pth) + YOLOv8 (best.pt)",
            "ab_error": self.ab_error,
            "fx_error": self.fx_error,
        }


model_manager = DualModelManager(DEFAULT_AB_WEIGHTS, DEFAULT_FX_WEIGHTS)


def _array_to_data_url(arr: np.ndarray) -> str:
    img = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _abnormality_cam(gray: Image.Image) -> tuple[float, np.ndarray]:
    """Compute abnormality probability and normalized Grad-CAM on denseblock3."""
    assert model_manager.ab_model is not None
    w, h = gray.size
    side = max(w, h)
    x = model_manager.eval_tf(gray).unsqueeze(0).to(model_manager.device)
    ab_model = model_manager.ab_model
    cam_layer = ab_model.features.denseblock3
    saved: dict[str, torch.Tensor] = {}

    hook = cam_layer.register_forward_hook(lambda m, i, o: saved.update(act=o))
    ab_model.eval()
    try:
        with torch.enable_grad():
            logit = ab_model(x)
            grads = torch.autograd.grad(logit[0, 0], saved["act"])[0]
    finally:
        hook.remove()

    act = saved["act"].detach()
    cam = F.relu((grads.mean((2, 3), keepdim=True) * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(side, side), mode="bilinear", align_corners=False)[0, 0]
    x0, y0 = (side - w) // 2, (side - h) // 2
    cam_np = cam[y0:y0 + h, x0:x0 + w].cpu().numpy()
    cam_norm = cam_np / (cam_np.max() + 1e-8)
    prob = float(torch.sigmoid(logit).item())
    return prob, cam_norm


def _draw_heat(rgb: np.ndarray, cam: np.ndarray, opacity: float) -> np.ndarray:
    heat = matplotlib.colormaps["jet"](cam)[..., :3] * 255.0
    alpha = (opacity * cam)[..., None]
    return np.clip(rgb * (1.0 - alpha) + heat * alpha, 0, 255).astype(np.uint8)


def _draw_boxes(rgb: np.ndarray, boxes: list[dict[str, Any]]) -> np.ndarray:
    canvas = Image.fromarray(rgb)
    pen = ImageDraw.Draw(canvas)
    width = max(2, canvas.width // 200)
    for b in boxes:
        x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
        pen.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=width)
    return np.array(canvas)


def _heat_inside_boxes(cam: np.ndarray, boxes: list[dict[str, Any]]) -> float:
    hot = cam >= HOT_THRESHOLD
    inside = np.zeros_like(hot, dtype=bool)
    for b in boxes:
        x1, y1 = max(int(b["x1"]), 0), max(int(b["y1"]), 0)
        x2, y2 = int(b["x2"]), int(b["y2"])
        inside[y1:y2, x1:x2] = True
    return float((hot & inside).sum() / max(int(hot.sum()), 1))


def _verdict(ab_flag: bool, fx_flag: bool, overlap: float) -> tuple[str, str]:
    if ab_flag and fx_flag:
        text = "Fracture likely: both abnormality and fracture models flag this image."
        if overlap < 0.10:
            text += " The heatmap is away from the green box, so inspect both areas."
        return "Fracture Likely", text
    if fx_flag:
        return "Possible Fracture", "Possible fracture: only the fracture detector flags this image."
    if ab_flag:
        return (
            "Abnormal (No Fracture Box)",
            "Abnormal, but no fracture box detected: this may be another finding or a subtle fracture.",
        )
    return "Normal / Unflagged", "Neither model flags this image."


def _select_condition(
    bone: str,
    ab_flag: bool,
    fx_flag: bool,
    injury_mechanism: str = "",
    symptoms: list[str] | None = None,
) -> dict[str, Any]:
    conditions = {c["id"]: c for c in KNOWLEDGEBASE.get("conditions", [])}
    sym_text = " ".join(symptoms or []).lower()
    if "Scaphoid" in bone or "carpal" in bone.lower():
        return conditions.get("scaphoid_fracture", {})
    if "metacarpal" in bone.lower() or "hand bone" in bone.lower():
        return conditions.get("metacarpal_fracture", {})
    if ab_flag or fx_flag:
        return conditions.get("distal_radius_fracture", {})
    if "No clear trauma" in injury_mechanism and ("numbness" in sym_text or "tingling" in sym_text):
        return conditions.get("carpal_tunnel_syndrome", {})
    if "No clear trauma" in injury_mechanism and "snuffbox" in sym_text:
        return conditions.get("de_quervains_tenosynovitis", {})
    return conditions.get("soft_tissue_sprain", {})


def _map_kb_v2_condition(condition_id: str, age_group: str) -> str | None:
    if age_group == "Child (under 18)" and condition_id in {
        "distal_radius_fracture",
        "scaphoid_fracture",
        "metacarpal_fracture",
    }:
        return "buckle_child"
    return {
        "distal_radius_fracture": "distal_radius_adult",
        "scaphoid_fracture": "scaphoid_adult",
        "metacarpal_fracture": "metacarpal_adult",
    }.get(condition_id)


def _parse_stage_number(healing_stage: str) -> int:
    prefix = healing_stage.split(".", 1)[0].strip()
    return int(prefix) if prefix.isdigit() else 0


def _query_wrist_kb_v2(
    condition_id: str,
    age_group: str,
    healing_stage: str,
) -> tuple[list[dict[str, str]], list[str]]:
    kb_cond = _map_kb_v2_condition(condition_id, age_group)
    if not kb_cond or not WRIST_KB_V2_RULES:
        return [], []
    stage_num = _parse_stage_number(healing_stage)
    matched = [
        r for r in WRIST_KB_V2_RULES
        if r.get("condition") == kb_cond and stage_num in r.get("stages", [])
    ]
    exercises: list[dict[str, str]] = []
    advice: list[str] = []
    for r in matched:
        ev = r.get("evidence") or {}
        source = ev.get("source", "")
        grade = ev.get("grade", "")
        precaution = f"{source} ({grade})" if source and grade else (source or "Stop if sharp pain or swelling worsens.")
        if r.get("type") == "exercise":
            exercises.append({
                "name": r.get("name", "Exercise"),
                "dosage": r.get("dose") or "As advised by physiotherapist",
                "instruction": r.get("text", ""),
                "precaution": precaution,
            })
        elif r.get("type") == "advice":
            advice.append(f"{r.get('name', 'Guidance')}: {r.get('text', '')}")
    return exercises, advice


def _build_clinical_guidance(
    ab_flag: bool,
    fx_flag: bool,
    bone: str,
    severity: str,
    healing_stage: str,
    age_group: str,
    symptoms: list[str],
    pain_score: int,
    injury_mechanism: str,
    history: str,
    red_flags: list[str],
) -> dict[str, Any]:
    urgent = len(red_flags) > 0
    safety_rules = KNOWLEDGEBASE.get("safety_rules", [])
    pathways = KNOWLEDGEBASE.get("rehabilitation_pathways", {})
    condition = _select_condition(bone, ab_flag, fx_flag, injury_mechanism, symptoms)

    blocked_exercises = False
    safety_alert: str | None = None
    recommendations: list[str] = []

    if urgent:
        blocked_exercises = True
        rule = next((r for r in safety_rules if r["id"] == "red_flag_urgent_referral"), None)
        safety_alert = (
            rule["approved_referral_response"]
            if rule
            else "URGENT: Red-flag symptoms reported. Seek immediate emergency evaluation."
        )
        recommendations.append(f"Red flags reported: {', '.join(red_flags)}.")
    elif (ab_flag or fx_flag) and healing_stage.startswith("0."):
        blocked_exercises = True
        rule = next((r for r in safety_rules if r["id"] == "acute_unimmobilized_fracture"), None)
        safety_alert = (
            rule["approved_referral_response"]
            if rule
            else "ACUTE PHASE: Immobilize wrist and obtain clinician review before exercises."
        )

    pathway = pathways.get(healing_stage, pathways.get("0. Not treated yet", {}))
    kb_v2_exercises, kb_v2_advice = _query_wrist_kb_v2(
        condition.get("id", ""), age_group, healing_stage
    )
    treatment_suggestions = list(pathway.get("treatment_suggestions", []))
    for item in kb_v2_advice:
        if item not in treatment_suggestions:
            treatment_suggestions.append(item)
    if blocked_exercises:
        exercises = []
    elif kb_v2_exercises:
        exercises = kb_v2_exercises
    else:
        exercises = list(pathway.get("exercises", []))
    restrictions = list(pathway.get("restrictions", []))
    reassessment = pathway.get("reassessment_criteria", "")

    if pain_score >= 7 and not urgent:
        recommendations.append(
            f"High pain score ({pain_score}/10): consider multimodal analgesia and prompt clinical re-assessment."
        )
    if "Fall on outstretched hand (FOOSH)" in injury_mechanism:
        recommendations.append(
            "FOOSH mechanism: inspect distal radius and scaphoid (anatomical snuffbox) carefully."
        )
    if age_group == "Adult (50 or over)" and (ab_flag or fx_flag):
        recommendations.append(
            "Age 50+: consider bone health / DEXA screening follow-up if fragility fracture is confirmed."
        )
    elif age_group == "Child (under 18)" and (ab_flag or fx_flag):
        recommendations.append(
            "Pediatric patient: evaluate for buckle/torus or growth-plate (Salter-Harris) involvement."
        )
    if history.strip():
        recommendations.append(f"Recorded history: \"{history.strip()}\"")

    return {
        "urgent_red_flag": urgent,
        "blocked_exercises": blocked_exercises,
        "safety_alert": safety_alert,
        "condition": {
            "name": condition.get("name", "Wrist Disorder"),
            "differential_considerations": condition.get("differential_considerations", []),
            "evidence": condition.get("evidence", {}),
        },
        "stage_name": pathway.get("stage_name", healing_stage),
        "goals": pathway.get("goals", []),
        "treatment_suggestions": treatment_suggestions,
        "exercises": exercises,
        "restrictions": restrictions,
        "reassessment_criteria": reassessment,
        "recommendations": recommendations,
        "disclaimer": KNOWLEDGEBASE.get("metadata", {}).get(
            "disclaimer",
            "For educational decision support only; does not replace clinical judgement.",
        ),
    }


@app.get("/")
async def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health() -> JSONResponse:
    return JSONResponse(model_manager.status())


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    ab_threshold: float | None = Form(None),
    fx_conf: float = Form(DEFAULT_FX_CONF),
    opacity: float = Form(0.5),
    bone: str = Form("Radius (wrist end)"),
    severity: str = Form("Mild: hairline or buckle, bone in position"),
    healing_stage: str = Form("0. Not treated yet"),
    age_group: str = Form("Adult (18-49)"),
    pain_score: int = Form(0),
    injury_mechanism: str = Form("Not specified"),
    symptoms: str = Form(""),
    red_flags: str = Form(""),
    patient_history: str = Form(""),
) -> JSONResponse:
    if model_manager.ab_model is None or model_manager.fx_model is None:
        raise HTTPException(
            status_code=503,
            detail=model_manager.ab_error or model_manager.fx_error or "Models not loaded.",
        )

    raw = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw))
        pil_img.load()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    gray = ImageOps.exif_transpose(pil_img).convert("L")
    rgb_8bit = to_8bit_rgb(gray)
    rgb_np = np.array(rgb_8bit)

    # 1. Abnormality model + Grad-CAM
    ab_prob, cam = _abnormality_cam(gray)
    eff_ab_thresh = model_manager.ab_threshold if ab_threshold is None else float(ab_threshold)
    ab_flag = ab_prob >= eff_ab_thresh

    # 2. Fracture YOLO model
    yolo_res = model_manager.fx_model.predict(
        rgb_8bit, imgsz=YOLO_IMG_SIZE, conf=float(fx_conf), verbose=False
    )[0]
    boxes: list[dict[str, Any]] = []
    if yolo_res.boxes is not None and len(yolo_res.boxes) > 0:
        xyxy = yolo_res.boxes.xyxy.cpu().numpy()
        confs = yolo_res.boxes.conf.cpu().numpy()
        for (x1, y1, x2, y2), c in zip(xyxy, confs):
            boxes.append({
                "x1": round(float(x1), 1),
                "y1": round(float(y1), 1),
                "x2": round(float(x2), 1),
                "y2": round(float(y2), 1),
                "confidence": round(float(c), 4),
            })

    fx_flag = len(boxes) > 0
    max_fx_conf = max((b["confidence"] for b in boxes), default=0.0)
    overlap = _heat_inside_boxes(cam, boxes) if fx_flag else 0.0
    verdict_label, verdict_text = _verdict(ab_flag, fx_flag, overlap)

    # Visuals
    heat_rgb = _draw_heat(rgb_np, cam, float(opacity))
    combined_rgb = _draw_boxes(heat_rgb, boxes)
    boxes_only_rgb = _draw_boxes(rgb_np, boxes)

    symptom_list = [s.strip() for s in symptoms.split(",") if s.strip()]
    red_flag_list = [r.strip() for r in red_flags.split(",") if r.strip()]

    clinical = _build_clinical_guidance(
        ab_flag=ab_flag,
        fx_flag=fx_flag,
        bone=bone,
        severity=severity,
        healing_stage=healing_stage,
        age_group=age_group,
        symptoms=symptom_list,
        pain_score=int(pain_score),
        injury_mechanism=injury_mechanism,
        history=patient_history,
        red_flags=red_flag_list,
    )

    return JSONResponse({
        "abnormality": {
            "probability": round(ab_prob, 4),
            "threshold": round(eff_ab_thresh, 4),
            "flagged": ab_flag,
        },
        "fracture": {
            "flagged": fx_flag,
            "box_count": len(boxes),
            "max_confidence": round(max_fx_conf, 4),
            "conf_threshold": round(float(fx_conf), 4),
            "boxes": boxes,
        },
        "overlap": round(overlap, 4),
        "verdict_label": verdict_label,
        "verdict_text": verdict_text,
        "clinical": clinical,
        "images": {
            "original": _array_to_data_url(rgb_np),
            "heatmap": _array_to_data_url(heat_rgb),
            "boxes": _array_to_data_url(boxes_only_rgb),
            "combined": _array_to_data_url(combined_rgb),
        },
    })


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("server:app", host=host, port=port, reload=False)
