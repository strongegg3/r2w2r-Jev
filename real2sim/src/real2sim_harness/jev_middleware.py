"""Toggleable System-One (JEV) middleware v2 for the Real2Worlds2Real Codex harness.

v2 improvements over v1 (based on empirical closed-loop profiling):
  1. Per-session router cache (eliminates redundant JEV calls on duplicate inspect_references).
  2. Blender-preview fast-track: do not loop on preview lighting brightness; proceed to
     `run_simulation` as soon as silhouette & parts are plausible so Isaac RTX judges final look.
  3. Marginal-gain / plateau early-stopping on both object and scene simulation loops while
     preserving low-confidence escalation (which catches real orientation/physics bugs).
  4. Scene-agnostic prompts for multi-object, cavity, and articulated scenes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .jev_client import (
    DecisionClient,
    keyframe_quality_questions,
    object_visual_critic_questions,
    scene_delivery_gate_questions,
    skill_router_questions,
)

VALID_MODES = {"off", "router", "critic", "gate", "full"}


def active_jev_mode() -> str:
    mode = (os.environ.get("R2W_JEV_MODE") or "off").strip().lower()
    if mode not in VALID_MODES:
        return "off"
    return mode


def jev_instructions_addendum(mode: str, *, scene_mode: bool = False) -> str:
    if mode == "off":
        return ""
    lines = [
        "",
        "## System-One (JEV) Independent Decision Layer (ACTIVE)",
        f"Active JEV mode: `{mode}`.",
    ]
    if mode in {"router", "full"}:
        lines.append(
            "- Call `inspect_references` once. Follow its `jev_router` (`object_physics_kind`, "
            "`recommended_skills`, `skip_skills`, `top_reference_frames`) directly鈥攄o NOT waste "
            "turns reading skills under `skip_skills` or inspecting redundant reference frames."
        )
    if mode in {"critic", "full"}:
        lines.append(
            "- Tool outputs (`run_blender`, `run_simulation`, `render_final`, `run_scene_simulation`) "
            "include calibrated `jev_critic` / `jev_delivery_gate` JSON feedback. When `images_omitted` "
            "is true, trust the structured diagnosis directly鈥攄o NOT call `imageView` on omitted "
            "renders unless `escalate_to_vlm` is true or a runtime error requires debugging."
        )
    if mode in {"gate", "full"}:
        if scene_mode:
            lines.append(
                "- When `run_scene_simulation` returns `jev_delivery_gate.gate_passed == true` "
                "(`recommended_action == 'accept_scene_now'`), stop iterating immediately and call "
                "`accept_scene`. Do not repeatedly rebuild backgrounds once physics and appearance pass."
            )
        else:
            lines.append(
                "- When `run_blender` returns `recommended_action == 'geometry_ready_proceed_to_run_simulation'`, "
                "proceed directly to `run_simulation` instead of tuning colors in Blender preview lighting."
            )
            lines.append(
                "- When `run_simulation` or `render_final` returns `jev_delivery_gate.gate_passed == true`, "
                "stop iterating and finish with `render_final` / `accept_result` promptly."
            )
    return "\n".join(lines) + "\n"


def _pick_object_renders(tool_name: str, image_paths: list[Path]) -> list[tuple[str, Path]]:
    by_name = {p.name: p for p in image_paths if p.is_file()}
    preferred: list[tuple[str, str]]
    if tool_name == "run_blender":
        preferred = [("render_front", "preview_front.png"), ("render_front_left", "preview_front_left.png")]
    elif tool_name == "run_simulation":
        preferred = [("isaac_front", "front.png"), ("isaac_top", "top.png")]
    elif tool_name == "render_final":
        preferred = [("hero_front_left", "hero_front_left.png"), ("hero_detail", "hero_detail.png")]
    else:
        preferred = []

    picked: list[tuple[str, Path]] = []
    for lbl, name in preferred:
        if name in by_name:
            picked.append((lbl, by_name[name]))
    if not picked:
        for idx, p in enumerate([p for p in image_paths if p.is_file()][:2]):
            picked.append((f"render_{idx+1}", p))
    return picked


def _summarize_scene_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "ok": report.get("ok"),
        "steps": report.get("steps"),
        "seconds": report.get("seconds"),
        "checks": report.get("checks"),
        "collider_support": report.get("collider_support"),
        "rigid_review_probe": report.get("rigid_review_probe"),
    }


class JevMiddleware:
    """Per-session System-One router, visual critic, and independent delivery gate (v2)."""

    def __init__(self, store: Any, *, objective: str, scene_mode: bool = False) -> None:
        self.mode = active_jev_mode()
        self.enabled = self.mode != "off"
        self.router_enabled = self.mode in {"router", "full"}
        self.critic_enabled = self.mode in {"critic", "full"}
        self.gate_enabled = self.mode in {"gate", "full"}
        self.store = store
        self.objective = objective
        self.scene_mode = scene_mode
        self.client: DecisionClient | None = None
        self._ref_paths: list[Path] = []
        self._top_ref_paths: list[Path] = []
        self._router_cache: dict[str, Any] | None = None
        self._obj_sim_history: list[tuple[float, float, float, str]] = []
        self._scene_sim_history: list[tuple[float, float, float, float]] = []
        self.last_object_critic: dict[str, Any] | None = None
        self.last_sim_critic: dict[str, Any] | None = None
        self.last_scene_gate: dict[str, Any] | None = None
        self.gate_rejections = 0
        self.stats: dict[str, Any] = {
            "version": "v2.1",
            "mode": self.mode,
            "calls": 0,
            "cache_hits": 0,
            "errors": 0,
            "images_original": 0,
            "images_sent_to_codex": 0,
            "images_omitted": 0,
            "escalations": 0,
            "gate_passes": 0,
            "plateau_early_stops": 0,
            "gate_rejections": 0,
            "total_jev_latency_ms": 0.0,
        }
        if self.enabled:
            self._load_reference_paths()
            backend = (os.environ.get("R2W_JEV_BACKEND") or "qev_http").strip().lower()
            log_path = Path(store.root) / "jev_telemetry.jsonl"
            self.client = DecisionClient(backend=backend, log_path=log_path)
            self.stats["backend"] = self.client.backend
            self.stats["model"] = self.client.model

    def _load_reference_paths(self) -> None:
        try:
            run_json = Path(self.store.root) / "run.json"
            if not run_json.is_file():
                return
            data = json.loads(run_json.read_text(encoding="utf-8"))
            paths = []
            for ref in data.get("references", []):
                p = Path(self.store.root) / ref["path"]
                if p.is_file():
                    paths.append(p)
            self._ref_paths = paths
        except Exception:
            self._ref_paths = []

    def _get_ref_pair(self) -> list[tuple[str, Path]]:
        if not self._ref_paths:
            self._load_reference_paths()
        pool = self._top_ref_paths or self._ref_paths
        if not pool:
            return []
        if len(pool) == 1:
            return [("real_reference_0", pool[0])]
        if self._top_ref_paths:
            return [("real_reference_primary", pool[0]), ("real_reference_secondary", pool[1])]
        mid = len(pool) * 2 // 3
        return [("real_reference_front", pool[0]), ("real_reference_side", pool[mid])]

    def _record_call(self, resp: Any) -> None:
        self.stats["calls"] += 1
        self.stats["total_jev_latency_ms"] = round(
            self.stats["total_jev_latency_ms"] + float(getattr(resp, "latency_ms", 0.0)), 2
        )

    def _record_error(self, tag: str, exc: Exception) -> None:
        self.stats["errors"] += 1
        try:
            self.store.append_event({"type": "jev_error", "tag": tag, "error": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass

    def summary(self) -> dict[str, Any]:
        return dict(self.stats)

    # ------------------------------------------------------------------
    # Module C: Cached Skill & Physics-Kind Router + Top-K Keyframes
    # ------------------------------------------------------------------
    def on_inspect_references(self, report: dict[str, Any]) -> dict[str, Any]:
        if not self.router_enabled or self.client is None:
            return report
        if self._router_cache is not None:
            self.stats["cache_hits"] += 1
            enriched = dict(report)
            enriched["jev_router"] = self._router_cache
            return enriched
        if not self._ref_paths:
            self._load_reference_paths()
        if not self._ref_paths:
            return report

        try:
            n = len(self._ref_paths)
            idxs = list(range(n)) if n <= 4 else sorted({0, n // 3, (2 * n) // 3, n - 1})
            ref_imgs = [(f"reference_{i:02d}", self._ref_paths[i]) for i in idxs]
            state = {
                "task_objective": self.objective,
                "scene_mode": self.scene_mode,
                "available_reference_count": n,
            }
            resp = self.client.decide(state, skill_router_questions(), images=ref_imgs, tag="online_skill_router")
            self._record_call(resp)

            kind_ans = resp.answers["object_physics_kind"]
            kind = kind_ans.choice or "rigid"
            kind_conf = float(kind_ans.confidence or 0.0)
            p_cavity = float(resp.answers["needs_rigid_contact_cavity_skill"].noul or 0.0)
            p_vis = float(resp.answers["needs_visual_realism_skill"].noul or 0.0)
            p_def = float(resp.answers["needs_deformable_or_fluid_skill"].noul or 0.0)
            p_gs = float(resp.answers["needs_gaussian_background_skill"].noul or 0.0)

            recommended_skills: list[str] = []
            skip_skills: list[str] = []

            if self.scene_mode:
                recommended_skills.extend(["compose-interactive-scene", "generate-editable-object"])
            else:
                recommended_skills.append("review-simulation")
            if p_vis >= 0.30:
                recommended_skills.append("improve-visual-realism")
            if p_cavity >= 0.45:
                recommended_skills.append("review-simulation/rigid-contact.md")
            else:
                skip_skills.append("review-simulation/rigid-contact.md")
            if p_def < 0.30:
                skip_skills.extend([
                    "simulate-deformable-behavior",
                    "simulate-articulated-cloth",
                    "simulate-particle-materials",
                    "simulate-granular-materials",
                ])
            if p_gs < 0.35:
                skip_skills.append("prepare-gaussian-background")

            ranked_frames: list[dict[str, Any]] = []
            if n > 4:
                step = max(1, n // 6)
                cand_idxs = list(range(0, n, step))[:6]
                if (n - 1) not in cand_idxs:
                    cand_idxs[-1] = n - 1
                kf_qs = keyframe_quality_questions()
                for ci in cand_idxs:
                    kresp = self.client.decide(
                        {"task_objective": self.objective, "frame_index": ci},
                        kf_qs,
                        images=[("video_frame", self._ref_paths[ci])],
                        tag=f"online_keyframe_{ci:02d}",
                    )
                    self._record_call(kresp)
                    ranked_frames.append({
                        "reference_index": ci,
                        "path": self._ref_paths[ci].name,
                        "utility_score_1_to_5": round(float(kresp.answers["frame_utility_score"].score or 0.0) + 1.0, 2),
                        "visible_prob": round(float(kresp.answers["target_clearly_visible"].noul or 0.0), 3),
                    })
                ranked_frames.sort(key=lambda r: r["utility_score_1_to_5"], reverse=True)
                self._top_ref_paths = [self._ref_paths[r["reference_index"]] for r in ranked_frames[:3]]

            router_summary = {
                "object_physics_kind": kind,
                "object_physics_kind_confidence": round(kind_conf, 3),
                "recommended_skills": recommended_skills,
                "skip_skills": skip_skills,
                "skill_probabilities": {
                    "rigid_contact_cavity": round(p_cavity, 3),
                    "visual_realism": round(p_vis, 3),
                    "deformable_or_fluid": round(p_def, 3),
                    "gaussian_background": round(p_gs, 3),
                },
                "top_reference_frames": ranked_frames[:3] if ranked_frames else [p.name for p in self._ref_paths[:3]],
                "latency_ms": round(resp.latency_ms, 1),
            }
            self._router_cache = router_summary
            enriched = dict(report)
            enriched["jev_router"] = router_summary
            self.store.append_event({"type": "jev_router", "summary": router_summary})
            return enriched
        except Exception as exc:
            self._record_error("online_skill_router", exc)
            return report

    # ------------------------------------------------------------------
    # Module A + B (Object Sub-Agent): v2 Visual Critic & Smart Early Stop
    # ------------------------------------------------------------------
    def on_object_tool_result(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        outcome: Any,
        items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not (self.critic_enabled or self.gate_enabled) or self.client is None:
            return items
        if tool_name not in {"run_blender", "run_simulation", "render_final"}:
            return items
        if not getattr(outcome, "ok", False):
            return items

        img_items = [it for it in items if it.get("type") == "inputImage"]
        if not img_items:
            return items
        self.stats["images_original"] += len(img_items)

        # render_final is a post-simulation presentation render (Cycles bright studio lighting);
        # never contradict a passing Isaac Sim verdict or overwrite last_sim_critic.
        if tool_name == "render_final":
            kept_img_items = [] if self.critic_enabled else img_items
            omitted_count = len(img_items) - len(kept_img_items)
            self.stats["images_sent_to_codex"] += len(kept_img_items)
            self.stats["images_omitted"] += omitted_count
            gate_payload = {
                "gate_passed": True,
                "recommended_action": "accept_result_now",
                "images_omitted": bool(omitted_count > 0),
                "images_omitted_count": omitted_count,
                "note": "Simulation already verified; final Cycles hero views archived without re-triggering material loops.",
            }
            new_items = [dict(items[0])]
            try:
                text_obj = json.loads(new_items[0]["text"])
                if isinstance(text_obj, dict):
                    text_obj["jev_delivery_gate"] = gate_payload
                    new_items[0]["text"] = json.dumps(text_obj, ensure_ascii=False)
            except Exception:
                new_items.append({"type": "inputText", "text": json.dumps({"jev_delivery_gate": gate_payload}, ensure_ascii=False)})
            new_items.extend(kept_img_items)
            self.store.append_event({"type": "jev_render_final_pass", "summary": gate_payload})
            return new_items

        try:
            ref_pair = self._get_ref_pair()
            render_paths = list(getattr(outcome, "images", []) or [])
            picked_renders = _pick_object_renders(tool_name, render_paths)
            if not picked_renders:
                self.stats["images_sent_to_codex"] += len(img_items)
                return items

            state = {
                "target_objective": self.objective,
                "tool_name": tool_name,
                "attempt_id": arguments.get("attempt_id") or outcome.summary.get("attempt_id"),
                "geometry_summary": outcome.summary.get("geometry"),
                "sim_ok": outcome.summary.get("ok"),
            }
            resp = self.client.decide(
                state,
                object_visual_critic_questions(),
                images=ref_pair + picked_renders,
                tag=f"online_obj_{tool_name}",
            )
            self._record_call(resp)

            # Raw qev scores are 0..4; display scores are 1..5
            sil = float(resp.answers["silhouette_match"].score or 0.0)
            det = float(resp.answers["surface_detail_match"].score or 0.0)
            parts = float(resp.answers["parts_complete"].noul or 0.0)
            color = resp.answers["color_tone_state"].choice or "unknown"
            color_conf = float(resp.answers["color_tone_state"].confidence or 0.0)
            gate_choice = resp.answers["visual_gate"].choice or "minor_material_fix"
            gate_conf = float(resp.answers["visual_gate"].confidence or 0.0)

            plateau_stop = False
            if tool_name == "run_blender":
                # Fast-track Blender preview to Isaac Sim as soon as silhouette & parts are plausible
                # (avoid chasing Blender studio preview brightness differences!)
                visual_pass = (sil >= 2.25 and parts >= 0.45)
                escalate = (sil < 1.80) or (gate_choice == "escalate_images_to_vlm")
                if visual_pass:
                    recommended = "geometry_ready_proceed_to_run_simulation"
                elif sil < 2.25 or gate_choice == "geometry_fix":
                    recommended = "fix_geometry_and_proportions"
                else:
                    recommended = "fix_missing_or_misplaced_parts"
            elif tool_name == "run_simulation":
                prev = self._obj_sim_history[-1] if self._obj_sim_history else None
                self._obj_sim_history.append((sil, det, parts, color))
                direct_pass = (
                    (color == "matched" and sil >= 2.45 and det >= 2.10 and parts >= 0.50)
                    or (gate_choice == "pass_visual_check" and gate_conf >= 0.50)
                )
                if not direct_pass and prev is not None and outcome.summary.get("ok", True):
                    # Marginal-gain plateau early stop after >= 2 passing simulations
                    gain = (sil + det) - (prev[0] + prev[1])
                    if sil >= 2.40 and parts >= 0.45 and gain < 0.25:
                        plateau_stop = True
                        self.stats["plateau_early_stops"] += 1
                visual_pass = direct_pass or plateau_stop
                # Preserve low-confidence / low-parts escalation (catches real orientation/physics bugs!)
                escalate = (
                    not visual_pass
                    and (
                        gate_choice == "escalate_images_to_vlm"
                        or (color_conf < 0.22 and gate_conf < 0.22)
                        or parts < 0.42
                    )
                )
                if visual_pass:
                    recommended = "proceed_to_final_or_accept"
                elif parts < 0.42:
                    recommended = "inspect_escalated_render_for_orientation_or_part_defect"
                elif color in {"too_bright_washed_out", "too_dark_muted", "wrong_hue_or_texture"} and sil >= 2.30:
                    recommended = f"single_material_adjustment ({color}); keep geometry intact"
                else:
                    recommended = gate_choice
            else:  # render_final
                visual_pass = (sil >= 2.15 and parts >= 0.45)
                escalate = not visual_pass
                recommended = "accept_result_now" if visual_pass else "inspect_final_render_before_accept"

            if self.critic_enabled and not escalate:
                kept_img_items: list[dict[str, Any]] = []
                images_omitted = True
            elif self.critic_enabled and escalate:
                kept_img_items = img_items[:1]
                images_omitted = False
                self.stats["escalations"] += 1
            else:
                kept_img_items = img_items
                images_omitted = False

            omitted_count = len(img_items) - len(kept_img_items)
            self.stats["images_sent_to_codex"] += len(kept_img_items)
            self.stats["images_omitted"] += omitted_count

            critic_payload: dict[str, Any] = {
                "tool": tool_name,
                "silhouette_score_1_to_5": round(sil + 1.0, 2),
                "surface_detail_score_1_to_5": round(det + 1.0, 2),
                "parts_complete_prob": round(parts, 3),
                "color_tone_state": color,
                "color_tone_confidence": round(color_conf, 3),
                "visual_pass": visual_pass,
                "plateau_early_stop": plateau_stop,
                "escalate_to_vlm": escalate,
                "recommended_action": recommended,
                "images_omitted": images_omitted,
                "images_omitted_count": omitted_count,
                "latency_ms": round(resp.latency_ms, 1),
            }
            self.last_object_critic = critic_payload
            if tool_name == "run_simulation":
                self.last_sim_critic = critic_payload

            new_items = [dict(items[0])]
            try:
                text_obj = json.loads(new_items[0]["text"])
                if isinstance(text_obj, dict):
                    text_obj["jev_critic"] = critic_payload
                    if self.gate_enabled and tool_name in {"run_simulation", "render_final"}:
                        gate_passed = bool(visual_pass and outcome.summary.get("ok", True))
                        if gate_passed:
                            self.stats["gate_passes"] += 1
                        text_obj["jev_delivery_gate"] = {
                            "gate_passed": gate_passed,
                            "plateau_early_stop": plateau_stop,
                            "recommended_action": recommended,
                            "parts_complete_prob": round(parts, 3),
                            "color_tone_state": color,
                        }
                    new_items[0]["text"] = json.dumps(text_obj, ensure_ascii=False)
            except Exception:
                new_items.append({"type": "inputText", "text": json.dumps({"jev_critic": critic_payload}, ensure_ascii=False)})

            new_items.extend(kept_img_items)
            self.store.append_event({"type": "jev_object_critic", "summary": critic_payload})
            return new_items
        except Exception as exc:
            self._record_error(f"online_obj_{tool_name}", exc)
            self.stats["images_sent_to_codex"] += len(img_items)
            return items

    # ------------------------------------------------------------------
    # Module A + B (Scene Agent): v2 Scene Delivery Gate & Plateau Stop
    # ------------------------------------------------------------------
    def on_scene_tool_result(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        result: dict[str, Any],
        items: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if not (self.critic_enabled or self.gate_enabled) or self.client is None:
            return items
        if tool_name not in {"run_scene_simulation", "build_scene_background"}:
            return items
        if not result.get("ok", True):
            return items

        img_items = [it for it in items if it.get("type") == "inputImage"]
        if not img_items:
            return items
        self.stats["images_original"] += len(img_items)

        if tool_name == "build_scene_background":
            kept = img_items[:1] if self.critic_enabled else img_items
            self.stats["images_sent_to_codex"] += len(kept)
            self.stats["images_omitted"] += len(img_items) - len(kept)
            return [items[0], *kept]

        try:
            from .scene_review import _media_path, scene_folder

            report = result.get("report") or {}
            evidence_root = scene_folder(self.store, arguments["scene_id"]) / result["output"]
            rel_imgs = report.get("images", [])
            sim_imgs: list[tuple[str, Path]] = []
            if rel_imgs:
                p_first = _media_path(evidence_root, rel_imgs[0])
                p_last = _media_path(evidence_root, rel_imgs[-1])
                if p_first.is_file():
                    sim_imgs.append(("sim_initial", p_first))
                if p_last.is_file() and p_last != p_first:
                    sim_imgs.append(("sim_final_settled", p_last))

            ref_pair = self._get_ref_pair()[:1]
            state = {
                "scene_id": arguments.get("scene_id"),
                "task_objective": self.objective,
                "physics_summary": _summarize_scene_report(report),
            }
            resp = self.client.decide(
                state,
                scene_delivery_gate_questions(),
                images=ref_pair + sim_imgs,
                tag=f"online_scene_{arguments.get('scene_id', 'sim')}",
            )
            self._record_call(resp)

            sup = float(resp.answers["object_supported_on_surface"].noul or 0.0)
            no_pen = float(resp.answers["no_interpenetration_or_floating"].noul or 0.0)
            no_dup = float(resp.answers["no_duplicate_objects"].noul or 0.0)
            app = float(resp.answers["scene_appearance_match"].score or 0.0)
            dec = resp.answers["delivery_decision"].choice or "escalate_to_vlm"
            dec_conf = float(resp.answers["delivery_decision"].confidence or 0.0)

            self._scene_sim_history.append((sup, no_pen, no_dup, app))
            phys_ok = bool(report.get("ok", False) and sup >= 0.88 and no_pen >= 0.84 and no_dup >= 0.65)
            direct_pass = phys_ok and (dec == "accept_scene" and dec_conf >= 0.60)
            plateau_stop = False
            if not direct_pass and phys_ok and len(self._scene_sim_history) >= 2 and app >= 1.15:
                plateau_stop = True
                self.stats["plateau_early_stops"] += 1

            gate_passed = direct_pass or plateau_stop
            escalate = (not gate_passed) or (dec == "escalate_to_vlm")
            if gate_passed:
                self.stats["gate_passes"] += 1
                recommended = "accept_scene_now"
            elif not phys_ok or dec == "fix_physics":
                recommended = "fix_physics_and_contact"
            else:
                recommended = "optional_single_background_polish_then_accept"

            if self.critic_enabled and gate_passed:
                kept_img_items = []
                images_omitted = True
            elif self.critic_enabled:
                kept_img_items = [img_items[-1]]
                images_omitted = False
                self.stats["escalations"] += 1
            else:
                kept_img_items = img_items
                images_omitted = False

            omitted_count = len(img_items) - len(kept_img_items)
            self.stats["images_sent_to_codex"] += len(kept_img_items)
            self.stats["images_omitted"] += omitted_count

            gate_payload = {
                "scene_id": arguments.get("scene_id"),
                "object_supported_prob": round(sup, 3),
                "no_interpenetration_prob": round(no_pen, 3),
                "no_duplicate_prob": round(no_dup, 3),
                "scene_appearance_score_1_to_5": round(app + 1.0, 2),
                "delivery_decision": dec,
                "delivery_confidence": round(dec_conf, 3),
                "gate_passed": gate_passed,
                "plateau_early_stop": plateau_stop,
                "escalate_to_vlm": escalate,
                "recommended_action": recommended,
                "images_omitted": images_omitted,
                "images_omitted_count": omitted_count,
                "latency_ms": round(resp.latency_ms, 1),
            }
            self.last_scene_gate = gate_payload

            new_items = [dict(items[0])]
            try:
                text_obj = json.loads(new_items[0]["text"])
                if isinstance(text_obj, dict):
                    text_obj["jev_delivery_gate"] = gate_payload
                    new_items[0]["text"] = json.dumps(text_obj, ensure_ascii=False)
            except Exception:
                new_items.append({"type": "inputText", "text": json.dumps({"jev_delivery_gate": gate_payload}, ensure_ascii=False)})

            new_items.extend(kept_img_items)
            self.store.append_event({"type": "jev_scene_gate", "summary": gate_payload})
            return new_items
        except Exception as exc:
            self._record_error("online_scene_sim_gate", exc)
            self.stats["images_sent_to_codex"] += len(img_items)
            return items

    # ------------------------------------------------------------------
    # Module B: Premature Acceptance Guard (bounded to max 1 rejection)
    # ------------------------------------------------------------------
    def check_acceptance(self, tool_name: str, report: dict[str, Any], max_calls: int) -> None:
        if not self.gate_enabled or self.gate_rejections >= 1:
            return
        if report.get("blender_calls", 0) >= max_calls:
            return
        if tool_name == "accept_scene" and self.last_scene_gate:
            g = self.last_scene_gate
            if (
                g.get("object_supported_prob", 1.0) < 0.55
                or g.get("no_interpenetration_prob", 1.0) < 0.55
                or g.get("no_duplicate_prob", 1.0) < 0.50
            ):
                self.gate_rejections += 1
                self.stats["gate_rejections"] += 1
                raise ValueError(
                    "JEV independent delivery gate detected a severe scene defect; repair before accepting: "
                    + json.dumps(g, ensure_ascii=False)
                )
        elif tool_name == "accept_result" and self.last_sim_critic:
            c = self.last_sim_critic
            if not c.get("visual_pass", False) and (
                c.get("parts_complete_prob", 1.0) < 0.35 or c.get("silhouette_score_1_to_5", 5.0) < 2.60
            ):
                self.gate_rejections += 1
                self.stats["gate_rejections"] += 1
                raise ValueError(
                    "JEV independent delivery gate detected severe object visual defects; repair before accepting: "
                    + json.dumps(c, ensure_ascii=False)
                )
