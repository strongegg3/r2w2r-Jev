"""Unified System One decision client for Real2Worlds2Real (JEV + Qwen-VL baseline).

Supports four pluggable backends behind the same typed (Noul / Choice / Score) interface:
  - ``qev_http``  : Local OpenJev/OneJev server (`qev serve` at /v1/systemone).
  - ``qev_local`` : In-process OpenJev/OneJev (`qev.mm_engine.MMDecisionEngine`).
  - ``typesafe``  : Official TypeSafe AI System One API (/v1/systemone).
  - ``qwen_vl``   : OpenAI-compatible Qwen-VL VLM endpoint for apples-to-apples comparison.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


@dataclass
class NoulSpec:
    instructions: Any = None
    criteria: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"type": "noul"}
        if self.instructions is not None:
            d["instructions"] = self.instructions
        if self.criteria is not None:
            d["criteria"] = self.criteria
        return d


@dataclass
class ChoiceSpec:
    instructions: Any
    criteria: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "choice",
            "instructions": self.instructions,
            "criteria": self.criteria,
        }


@dataclass
class ScoreSpec:
    instructions: Any
    criteria: list[Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "score",
            "instructions": self.instructions,
            "criteria": self.criteria,
        }


QuestionSpec = NoulSpec | ChoiceSpec | ScoreSpec


@dataclass
class DecisionAnswer:
    type: str
    raw: dict[str, Any]
    noul: float | None = None
    choice: str | None = None
    probabilities: dict[str, float] | None = None
    confidence: float | None = None
    score: float | None = None
    legend: dict[str, Any] | None = None

    @classmethod
    def from_raw(cls, data: dict[str, Any]) -> "DecisionAnswer":
        qtype = str(data.get("type", "unknown"))
        noul_val = float(data["noul"]) if "noul" in data and data["noul"] is not None else None
        probs = data.get("probabilities")
        if isinstance(probs, dict):
            probs = {str(k): float(v) for k, v in probs.items()}
        conf = float(data["confidence"]) if "confidence" in data and data["confidence"] is not None else None
        if conf is None:
            if noul_val is not None:
                conf = max(noul_val, 1.0 - noul_val)
            elif probs:
                conf = max(probs.values())
        score_val = float(data["score"]) if "score" in data and data["score"] is not None else None
        choice_val = str(data["choice"]) if "choice" in data and data["choice"] is not None else None
        return cls(
            type=qtype,
            raw=data,
            noul=noul_val,
            choice=choice_val,
            probabilities=probs,
            confidence=conf,
            score=score_val,
            legend=data.get("legend"),
        )


@dataclass
class DecisionResponse:
    backend: str
    model: str
    answers: dict[str, DecisionAnswer]
    latency_ms: float
    usage: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    parse_ok: bool = True
    raw_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model": self.model,
            "latency_ms": round(self.latency_ms, 2),
            "parse_ok": self.parse_ok,
            "usage": self.usage,
            "meta": self.meta,
            "answers": {k: v.raw for k, v in self.answers.items()},
        }


def encode_image_data_uri(
    image_ref: str | Path | Any,
    *,
    max_side: int = 768,
    jpeg_quality: int = 88,
) -> str:
    """Load an image path or PIL Image, resize preserving aspect ratio, and return a JPEG data URI."""
    from PIL import Image

    if isinstance(image_ref, str) and image_ref.startswith("data:image/"):
        return image_ref
    if isinstance(image_ref, (str, Path)):
        with Image.open(image_ref) as im:
            img = im.convert("RGB")
    elif hasattr(image_ref, "convert"):
        img = image_ref.convert("RGB")
    else:
        raise TypeError(f"Unsupported image reference: {type(image_ref).__name__}")

    if max_side and max(img.size) > max_side:
        scale = max_side / float(max(img.size))
        new_size = (max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale))))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=jpeg_quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _normalize_questions(questions: dict[str, QuestionSpec | dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k, v in questions.items():
        if hasattr(v, "to_dict"):
            out[k] = v.to_dict()
        elif isinstance(v, dict):
            out[k] = dict(v)
        else:
            raise TypeError(f"Unsupported question spec for {k!r}: {type(v).__name__}")
    return out


def _build_qwen_prompt(state: Any, qdict: dict[str, dict[str, Any]], image_labels: list[str]) -> str:
    schema_lines = []
    for qname, q in qdict.items():
        qt = q["type"]
        instr = q.get("instructions", "")
        if qt == "noul":
            schema_lines.append(
                f'- "{qname}" (boolean probability): {instr}. Return {{"type": "noul", "noul": <float in [0,1]>}}.'
            )
        elif qt == "choice":
            opts = q.get("criteria", {})
            opt_desc = "; ".join(f"{k}: {v}" for k, v in opts.items())
            schema_lines.append(
                f'- "{qname}" (single choice from {list(opts.keys())}): {instr}. Options: {opt_desc}. '
                f'Return {{"type": "choice", "choice": "<best_key>", "probabilities": {{...sum to 1.0...}}, "confidence": <max_prob>}}.'
            )
        elif qt == "score":
            levels = q.get("criteria", [])
            lvl_desc = ", ".join(f"{i+1}={lbl}" for i, lbl in enumerate(levels))
            schema_lines.append(
                f'- "{qname}" (ordered score 1..{len(levels)}): {instr}. Scale: {lvl_desc}. '
                f'Return {{"type": "score", "score": <float in [1,{len(levels)}]>, "probabilities": {{"1": p1, ...}}, "confidence": <max_prob>}}.'
            )

    img_note = ""
    if image_labels:
        img_note = "Attached images in order:\n" + "\n".join(
            f"  <image:{i+1}> = {lbl}" for i, lbl in enumerate(image_labels)
        ) + "\n\n"

    state_str = json.dumps(state, ensure_ascii=False, indent=2) if not isinstance(state, str) else state
    return (
        "You are a calibrated System One decision evaluator. "
        "Evaluate the state and images against every question below and return ONLY valid JSON "
        "matching the exact schema (no markdown fences, no extra prose).\n\n"
        f"{img_note}"
        f"STATE:\n{state_str}\n\n"
        "QUESTIONS:\n" + "\n".join(schema_lines) + "\n\n"
        'Return a JSON object with a single top-level key "answers" mapping each question name to its structured answer.'
    )


def _extract_json_object(text: str) -> dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, flags=re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def _coerce_vlm_answers(
    raw_answers: dict[str, Any],
    qdict: dict[str, dict[str, Any]],
) -> tuple[dict[str, DecisionAnswer], bool]:
    parsed: dict[str, DecisionAnswer] = {}
    all_ok = True
    for qname, q in qdict.items():
        qt = q["type"]
        val = raw_answers.get(qname)
        if not isinstance(val, dict):
            all_ok = False
            parsed[qname] = DecisionAnswer(type=qt, raw={"type": qt, "error": f"missing_or_invalid:{val}"})
            continue
        item = dict(val)
        item["type"] = qt
        if qt == "noul":
            try:
                p = float(item.get("noul", 0.5))
                p = max(0.0, min(1.0, p))
                item["noul"] = p
            except Exception:
                all_ok = False
                item["noul"] = 0.5
        elif qt == "choice":
            valid_keys = list(q.get("criteria", {}).keys())
            probs_raw = item.get("probabilities") if isinstance(item.get("probabilities"), dict) else {}
            probs: dict[str, float] = {}
            for k in valid_keys:
                try:
                    probs[k] = max(0.0, float(probs_raw.get(k, 0.0)))
                except Exception:
                    probs[k] = 0.0
            s = sum(probs.values())
            if s > 0:
                probs = {k: v / s for k, v in probs.items()}
            else:
                ch = str(item.get("choice", valid_keys[0]))
                if ch not in valid_keys:
                    ch = valid_keys[0]
                    all_ok = False
                probs = {k: (1.0 if k == ch else 0.0) for k in valid_keys}
            best = max(probs.items(), key=lambda kv: kv[1])[0]
            item["choice"] = best
            item["probabilities"] = probs
            item["confidence"] = probs[best]
        elif qt == "score":
            n_levels = len(q.get("criteria", []))
            probs_raw = item.get("probabilities") if isinstance(item.get("probabilities"), dict) else {}
            probs = {}
            for i in range(1, n_levels + 1):
                sk = str(i)
                try:
                    probs[sk] = max(0.0, float(probs_raw.get(sk, 0.0)))
                except Exception:
                    probs[sk] = 0.0
            s = sum(probs.values())
            if s > 0:
                probs = {k: v / s for k, v in probs.items()}
                exp_score = sum(int(k) * v for k, v in probs.items())
                item["probabilities"] = probs
                item["score"] = float(item.get("score", exp_score))
                item["confidence"] = max(probs.values())
            else:
                try:
                    sc = float(item.get("score", (n_levels + 1) / 2.0))
                except Exception:
                    sc = (n_levels + 1) / 2.0
                    all_ok = False
                item["score"] = max(1.0, min(float(n_levels), sc))
                item["confidence"] = float(item.get("confidence", 0.5))
        parsed[qname] = DecisionAnswer.from_raw(item)
    return parsed, all_ok


class DecisionClient:
    """Unified client supporting OneJev (HTTP / local PyTorch), TypeSafe API, and Qwen-VL."""

    def __init__(
        self,
        backend: str | None = None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        device: str = "cuda:0",
        dtype: str = "bfloat16",
        max_image_side: int = 768,
        timeout: float = 120.0,
        log_path: str | Path | None = None,
    ) -> None:
        self.backend = (backend or os.environ.get("R2W_JEV_BACKEND") or "qev_http").strip().lower()
        self.device = device
        self.dtype = dtype
        self.max_image_side = max_image_side
        self.timeout = timeout
        lp = log_path or os.environ.get("R2W_JEV_LOG")
        self.log_path = Path(lp) if lp else None
        self._local_engine = None
        self._openai_client = None

        if self.backend == "qev_http":
            self.base_url = (base_url or os.environ.get("R2W_JEV_URL") or os.environ.get("QEV_BASE_URL") or "http://127.0.0.1:8100").rstrip("/")
            self.api_key = api_key or "local"
            self.model = model or os.environ.get("R2W_JEV_MODEL") or "jev-latest"
        elif self.backend == "qev_local":
            self.base_url = "local"
            self.api_key = "local"
            default_local = os.path.expanduser("~/models/real2worlds2real/OneJev1.6-9B")
            self.model = model or os.environ.get("R2W_JEV_MODEL") or default_local
        elif self.backend == "typesafe":
            self.base_url = (base_url or os.environ.get("TYPESAFE_BASE_URL") or "https://api.typesafe.ai").rstrip("/")
            self.api_key = api_key or os.environ.get("TYPESAFE_API_KEY") or ""
            self.model = model or os.environ.get("TYPESAFE_MODEL") or "jev-latest"
        elif self.backend == "qwen_vl":
            self.base_url = (
                base_url
                or os.environ.get("QWEN_VL_BASE_URL")
                or os.environ.get("DASHSCOPE_BASE_URL")
                or "https://dashscope.aliyuncs.com/compatible-mode/v1"
            ).rstrip("/")
            self.api_key = (
                api_key
                or os.environ.get("QWEN_VL_API_KEY")
                or os.environ.get("DASHSCOPE_API_KEY")
                or ""
            )
            self.model = model or os.environ.get("QWEN_VL_MODEL") or "qwen-vl-max"
        else:
            raise ValueError(f"Unknown backend {self.backend!r}; expected qev_http, qev_local, typesafe, or qwen_vl")

    def _ensure_local_engine(self) -> Any:
        if self._local_engine is not None:
            return self._local_engine
        from qev.calibrate import Calibration
        from qev.mm_engine import MMDecisionEngine, local_model_dir

        model_path = local_model_dir(self.model)
        calib_file = Path(model_path) / "calibration.json"
        calib = Calibration.load(str(calib_file)) if calib_file.exists() else None
        self._local_engine = MMDecisionEngine(
            model_path,
            device=self.device,
            dtype=self.dtype,
            calibration=calib,
            allow_local_paths=True,
            cuda_graphs=False,
        )
        return self._local_engine

    def _ensure_openai_client(self) -> Any:
        if self._openai_client is not None:
            return self._openai_client
        if not self.api_key:
            raise RuntimeError(
                "Missing Qwen-VL API key: set QWEN_VL_API_KEY or DASHSCOPE_API_KEY before calling qwen_vl backend."
            )
        from openai import OpenAI

        self._openai_client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)
        return self._openai_client

    def _append_log(self, tag: str, response: DecisionResponse, num_images: int, question_names: list[str]) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": time.time(),
            "tag": tag,
            "num_images": num_images,
            "questions": question_names,
            **response.to_dict(),
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def decide(
        self,
        state: Any,
        questions: dict[str, QuestionSpec | dict[str, Any]],
        *,
        images: Sequence[tuple[str, str | Path | Any]] | Sequence[str | Path | Any] | None = None,
        tag: str = "decision",
        debias: int = 1,
    ) -> DecisionResponse:
        """Evaluate typed questions against state and optional images.

        ``images`` can be a list of paths/PIL images or a list of ``(label, path_or_img)`` tuples.
        When images are provided and ``state`` does not already contain ``<image:1>``, placeholders
        are automatically attached to a shallow copy of ``state`` under ``attached_images``.
        """
        qdict = _normalize_questions(questions)
        media_items: list[dict[str, Any]] = []
        image_labels: list[str] = []
        data_uris: list[str] = []

        if images:
            for idx, entry in enumerate(images):
                if isinstance(entry, tuple) and len(entry) == 2:
                    lbl, ref = str(entry[0]), entry[1]
                else:
                    lbl, ref = f"image_{idx+1}", entry
                uri = encode_image_data_uri(ref, max_side=self.max_image_side)
                image_labels.append(lbl)
                data_uris.append(uri)
                media_items.append({"type": "image", "data": uri})

        effective_state = state
        if media_items:
            state_json = json.dumps(state, ensure_ascii=False) if not isinstance(state, str) else state
            if "<image:1>" not in state_json:
                img_map = {lbl: f"<image:{i+1}>" for i, lbl in enumerate(image_labels)}
                if isinstance(state, dict):
                    effective_state = dict(state)
                    effective_state["attached_images"] = img_map
                else:
                    effective_state = {"context": state, "attached_images": img_map}

        t0 = time.perf_counter()
        if self.backend in ("qev_http", "typesafe"):
            resp = self._call_systemone_http(effective_state, qdict, media_items, debias=debias)
        elif self.backend == "qev_local":
            resp = self._call_qev_local(effective_state, qdict, media_items, debias=debias)
        elif self.backend == "qwen_vl":
            resp = self._call_qwen_vl(effective_state, qdict, data_uris, image_labels)
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")
        resp.latency_ms = (time.perf_counter() - t0) * 1000.0
        self._append_log(tag, resp, len(media_items), list(qdict.keys()))
        return resp

    def _call_systemone_http(
        self,
        state: Any,
        qdict: dict[str, dict[str, Any]],
        media_items: list[dict[str, Any]],
        *,
        debias: int = 1,
    ) -> DecisionResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "state": state,
            "questions": qdict,
        }
        if media_items:
            body["media"] = media_items
        url = f"{self.base_url}/v1/systemone"
        if self.backend == "qev_http":
            url += f"?debias={int(debias)}"
        raw_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        req = urllib.request.Request(url, data=raw_bytes, headers=headers, method="POST")
        # Bypass proxy for localhost qev_http
        if self.backend == "qev_http" and ("127.0.0.1" in self.base_url or "localhost" in self.base_url):
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
        else:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
        answers = {k: DecisionAnswer.from_raw(v) for k, v in data.get("answers", {}).items()}
        return DecisionResponse(
            backend=self.backend,
            model=str(data.get("model", self.model)),
            answers=answers,
            latency_ms=0.0,
            usage=data.get("usage", {}),
            meta=data.get("qev", {}),
        )

    def _call_qev_local(
        self,
        state: Any,
        qdict: dict[str, dict[str, Any]],
        media_items: list[dict[str, Any]],
        *,
        debias: int = 1,
    ) -> DecisionResponse:
        from qev.schema import SystemOneRequest

        engine = self._ensure_local_engine()
        payload: dict[str, Any] = {
            "model": Path(self.model).name,
            "state": state,
            "questions": qdict,
        }
        if media_items:
            payload["media"] = media_items
        req = SystemOneRequest.model_validate(payload)
        response, meta = engine.decide(req, debias=debias, debug=False)
        dumped = response.model_dump()
        answers = {k: DecisionAnswer.from_raw(v) for k, v in dumped.get("answers", {}).items()}
        return DecisionResponse(
            backend="qev_local",
            model=Path(self.model).name,
            answers=answers,
            latency_ms=0.0,
            usage=dumped.get("usage", {}),
            meta=meta if isinstance(meta, dict) else {},
        )

    def _call_qwen_vl(
        self,
        state: Any,
        qdict: dict[str, dict[str, Any]],
        data_uris: list[str],
        image_labels: list[str],
    ) -> DecisionResponse:
        client = self._ensure_openai_client()
        prompt_text = _build_qwen_prompt(state, qdict, image_labels)
        content: list[dict[str, Any]] = []
        for uri in data_uris:
            content.append({"type": "image_url", "image_url": {"url": uri}})
        content.append({"type": "text", "text": prompt_text})

        completion = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            temperature=0.0,
        )
        raw_text = completion.choices[0].message.content or ""
        usage = {}
        if getattr(completion, "usage", None) is not None:
            usage = {
                "input_tokens": getattr(completion.usage, "prompt_tokens", 0),
                "output_tokens": getattr(completion.usage, "completion_tokens", 0),
                "total_tokens": getattr(completion.usage, "total_tokens", 0),
            }
        try:
            obj = _extract_json_object(raw_text)
            raw_answers = obj.get("answers", obj) if isinstance(obj, dict) else {}
            answers, parse_ok = _coerce_vlm_answers(raw_answers, qdict)
        except Exception as exc:
            parse_ok = False
            answers = {
                k: DecisionAnswer(type=q["type"], raw={"type": q["type"], "error": f"json_parse_error:{exc}"})
                for k, q in qdict.items()
            }
        return DecisionResponse(
            backend="qwen_vl",
            model=self.model,
            answers=answers,
            latency_ms=0.0,
            usage=usage,
            meta={"json_parse_ok": parse_ok},
            parse_ok=parse_ok,
            raw_text=raw_text,
        )


# ---------------------------------------------------------------------------
# Standard Real2Worlds2Real System One Question Templates
# ---------------------------------------------------------------------------

def object_visual_critic_questions() -> dict[str, QuestionSpec]:
    return {
        "silhouette_match": ScoreSpec(
            instructions="How well does the reconstructed 3D object's overall silhouette, aspect ratio, and crown/shoulder shape match the target object in the real reference photos?",
            criteria=[
                "completely wrong shape",
                "noticeable geometric distortion",
                "roughly similar but clear shape defects",
                "good match with minor shape differences",
                "faithful match to reference silhouette",
            ],
        ),
        "color_tone_state": ChoiceSpec(
            instructions="Compare the rendered object's color brightness, saturation, and skin tone against the target object in the real reference photos.",
            criteria={
                "matched": "Color, brightness, and mottled hue match the real reference well.",
                "too_bright_washed_out": "Noticeably too bright, pale, salmon/pinkish, or washed out compared to the reference.",
                "too_dark_muted": "Noticeably too dark, burgundy/brownish, muddy, or missing the brighter warm highlights.",
                "wrong_hue_or_texture": "Wrong dominant hue, uniform plastic color, or missing key mottled/speckled patterns.",
            },
        ),
        "surface_detail_match": ScoreSpec(
            instructions="How accurately do the surface texture details (mottling, speckles, specular gloss, and stem/small parts) match the real reference object?",
            criteria=[
                "missing or broken texture/parts",
                "very coarse or artificial look",
                "partial match, key details missing or off",
                "good match with minor surface imperfections",
                "high fidelity surface detail and parts",
            ],
        ),
        "parts_complete": NoulSpec(
            instructions="Are all required visible parts of the reconstructed object (e.g. main body, handle, rim, interior cavity, lid, or stem) present, intact, and plausibly oriented without floating, detachment, or tipping over?",
        ),
        "visual_gate": ChoiceSpec(
            instructions="Based on the reference photos and current renders, what should the object-building agent do next?",
            criteria={
                "pass_visual_check": "Visual quality is sufficient; proceed to simulation or final delivery without further visual edits.",
                "minor_material_fix": "Geometry is good; only adjust material/albedo/color-management/texture brightness or mottling.",
                "geometry_fix": "Fix mesh shape, proportions, crown/lobes, or part placement before accepting.",
                "escalate_images_to_vlm": "Uncertain or ambiguous visual artifacts; escalate raw images to the full VLM for manual inspection.",
            },
        ),
    }


def scene_delivery_gate_questions() -> dict[str, QuestionSpec]:
    return {
        "object_supported_on_surface": NoulSpec(
            instructions="In the settled simulation render and physics report, are the target object(s) stably resting on their support surface?",
        ),
        "no_interpenetration_or_floating": NoulSpec(
            instructions="Is the settled scene free of obvious visual interpenetration, floating gaps, or exploded geometry?",
        ),
        "no_duplicate_objects": NoulSpec(
            instructions="Does the scene contain the intended target object(s) cleanly without unintended duplicate or ghost instances?",
        ),
        "scene_appearance_match": ScoreSpec(
            instructions="How closely do the tabletop surface, target object appearance, and overall staging match the real reference scene?",
            criteria=[
                "very poor match",
                "major visual discrepancies",
                "acceptable approximate match",
                "good match with minor appearance differences",
                "very close match to reference scene",
            ],
        ),
        "delivery_decision": ChoiceSpec(
            instructions="Given the simulation renders and physics metrics, should the scene agent accept the scene now or continue iterating?",
            criteria={
                "accept_scene": "Physics and visual staging are acceptable; stop iterating and call accept_scene.",
                "refine_background": "Physics is fine, but the tabletop/background visual appearance needs another build pass.",
                "fix_physics": "Physics contact, collision, or settling failed; repair physics before accepting.",
                "escalate_to_vlm": "Unclear or borderline quality; escalate raw images to the full VLM agent.",
            },
        ),
    }


def skill_router_questions() -> dict[str, QuestionSpec]:
    return {
        "object_physics_kind": ChoiceSpec(
            instructions="Based on the task objective and reference photos, what is the primary physical category of the target object to reconstruct?",
            criteria={
                "rigid": "Solid rigid body (e.g. fruit, mug, box, block, bottle without complex internal articulation).",
                "articulated": "Multi-part mechanism with hinges, drawers, lids, or rotating joints.",
                "cloth": "Thin deformable sheet, garment, towel, or fabric.",
                "soft_solid": "Volumetric elastic or squishy deformable solid (e.g. sponge, plush).",
                "fluid_or_granular": "Liquids, powders, sand, beans, or pouring particles.",
                "optical_glass": "Transparent glass or refractive optical container.",
            },
        ),
        "needs_rigid_contact_cavity_skill": NoulSpec(
            instructions="Does this task involve an open vessel, hollow cavity, thin-walled container, or tight rigid-part insertion/mating that requires the specialized rigid-contact cavity skill?",
        ),
        "needs_visual_realism_skill": NoulSpec(
            instructions="Does faithful reconstruction of this target object benefit from reading the improve-visual-realism skill for surface texture, mottling, and shading?",
        ),
        "needs_deformable_or_fluid_skill": NoulSpec(
            instructions="Does this task require deformable cloth, soft-body, rope, or fluid/granular simulation skills?",
        ),
        "needs_gaussian_background_skill": NoulSpec(
            instructions="Does the task explicitly require reconstructing a photorealistic 3D Gaussian Splatting room background rather than a clean tabletop support?",
        ),
    }


def keyframe_quality_questions(target_description: str | None = None) -> dict[str, QuestionSpec]:
    desc = target_description or "the target object(s) described in the task state"
    return {
        "target_clearly_visible": NoulSpec(
            instructions=f"Are {desc} clearly visible, unoccluded, and in sharp focus in this video frame?",
        ),
        "frame_utility_score": ScoreSpec(
            instructions="How useful is this reference frame for reconstructing the target object's 3D shape, color, and tabletop context?",
            criteria=[
                "unusable / blurry / target occluded",
                "poor angle or low clarity",
                "moderately useful",
                "clear and informative view",
                "ideal canonical reference view",
            ],
        ),
    }
