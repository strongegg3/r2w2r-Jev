#!/usr/bin/env python3
"""Phase 1 Offline Replay Benchmark for JEV vs. Qwen-VL on Real2Worlds2Real runs.

Replays saved images and physics reports from a completed run directory (default:
`runs/2026-12-13_fruits_gpt-6-sol-medium`) without re-running Blender or Isaac Sim.

Examples:
    # Local OneJev1.6-9B (in-process PyTorch, no server needed):
    python real2sim/scripts/profiling/eval_jev_offline.py --backend qev_local

    # Local `qev serve` HTTP server:
    python real2sim/scripts/profiling/eval_jev_offline.py --backend qev_http --url http://127.0.0.1:8000

    # Qwen-VL API baseline (after setting QWEN_VL_API_KEY or DASHSCOPE_API_KEY):
    python real2sim/scripts/profiling/eval_jev_offline.py --backend qwen_vl --model qwen-vl-max
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "real2sim" / "src"))

from real2sim_harness.jev_client import (
    DecisionClient,
    keyframe_quality_questions,
    object_visual_critic_questions,
    scene_delivery_gate_questions,
    skill_router_questions,
)


def _find_run_paths(run_dir: Path) -> tuple[Path, Path]:
    results_dir = run_dir / "results"
    scene_runs = sorted(results_dir.glob("run-*"))
    if not scene_runs:
        raise FileNotFoundError(f"No scene run-* found under {results_dir}")
    scene_run = scene_runs[-1]
    obj_runs = sorted((scene_run / "scene-object-runs").glob("run-*"))
    if not obj_runs:
        raise FileNotFoundError(f"No object run-* found under {scene_run / 'scene-object-runs'}")
    return scene_run, obj_runs[-1]


def _summarize_runtime_report(report_path: Path) -> dict[str, Any]:
    d = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        "ok": d.get("ok"),
        "steps": d.get("steps"),
        "seconds": d.get("seconds"),
        "checks": d.get("checks"),
        "collider_support": d.get("collider_support"),
        "rigid_review_probe": d.get("rigid_review_probe"),
    }


def run_suite_skill_router(client: DecisionClient, scene_run: Path) -> dict[str, Any]:
    ref_dir = scene_run / "references"
    refs = [
        ("reference_view_00", ref_dir / "00.jpg"),
        ("reference_view_04", ref_dir / "04.jpg"),
        ("reference_view_08", ref_dir / "08.jpg"),
        ("reference_view_11", ref_dir / "11.jpg"),
    ]
    state = {
        "task_objective": (
            "Reconstruct the visible tabletop and the red apple at the center of the supplied "
            "walk-around video as one editable rigid fruit in an Isaac Sim PhysX scene."
        ),
        "available_reference_count": 12,
    }
    resp = client.decide(state, skill_router_questions(), images=refs, tag="suite3_skill_router")

    # Ground truth from real2worlds2real run analysis
    gt = {
        "object_physics_kind": "rigid",
        "needs_rigid_contact_cavity_skill": False,
        "needs_visual_realism_skill": True,
        "needs_deformable_or_fluid_skill": False,
        "needs_gaussian_background_skill": False,
    }
    checks = {
        "object_physics_kind": resp.answers["object_physics_kind"].choice == gt["object_physics_kind"],
        "needs_rigid_contact_cavity_skill": (resp.answers["needs_rigid_contact_cavity_skill"].noul < 0.5) == (not gt["needs_rigid_contact_cavity_skill"]),
        "needs_visual_realism_skill": (resp.answers["needs_visual_realism_skill"].noul >= 0.5) == gt["needs_visual_realism_skill"],
        "needs_deformable_or_fluid_skill": (resp.answers["needs_deformable_or_fluid_skill"].noul < 0.5) == (not gt["needs_deformable_or_fluid_skill"]),
        "needs_gaussian_background_skill": (resp.answers["needs_gaussian_background_skill"].noul < 0.5) == (not gt["needs_gaussian_background_skill"]),
    }
    return {
        "ground_truth": gt,
        "checks": checks,
        "accuracy": sum(checks.values()) / len(checks),
        "response": resp.to_dict(),
    }


def run_suite_keyframe_scoring(client: DecisionClient, scene_run: Path) -> list[dict[str, Any]]:
    ref_dir = scene_run / "references"
    results = []
    for idx in ["00", "02", "04", "06", "08", "10", "11"]:
        fp = ref_dir / f"{idx}.jpg"
        if not fp.exists():
            continue
        state = {
            "task": "Select the sharpest, most informative reference views of the red apple on the wooden tabletop.",
            "frame_id": idx,
        }
        resp = client.decide(state, keyframe_quality_questions(), images=[("video_frame", fp)], tag=f"suite3_keyframe_{idx}")
        results.append({
            "frame_id": idx,
            "target_clearly_visible_p": resp.answers["target_clearly_visible"].noul,
            "frame_utility_score": resp.answers["frame_utility_score"].score,
            "latency_ms": round(resp.latency_ms, 1),
            "response": resp.to_dict(),
        })
    results.sort(key=lambda x: x["frame_utility_score"] or 0.0, reverse=True)
    return results


def run_suite_object_critic(client: DecisionClient, scene_run: Path, obj_run: Path) -> list[dict[str, Any]]:
    ref_dir = scene_run / "references"
    ref_pair = [
        ("real_reference_front", ref_dir / "00.jpg"),
        ("real_reference_side", ref_dir / "08.jpg"),
    ]
    # Historical Codex decisions extracted from 08-apple RPC log for reference comparison
    cases = [
        {
            "case_id": "attempt-001_blender",
            "stage": "blender_preview",
            "attempt": "attempt-001",
            "renders": [
                ("render_front", obj_run / "attempts/attempt-001/preview_front.png"),
                ("render_front_left", obj_run / "attempts/attempt-001/preview_front_left.png"),
            ],
            "codex_historical_verdict": "Too bright/pink draft with exaggerated top lobes -> edited material & lobes",
            "expected_color": "too_bright_washed_out",
            "expected_pass": False,
        },
        {
            "case_id": "attempt-002_blender",
            "stage": "blender_preview",
            "attempt": "attempt-002",
            "renders": [
                ("render_front", obj_run / "attempts/attempt-002/preview_front.png"),
                ("render_front_left", obj_run / "attempts/attempt-002/preview_front_left.png"),
            ],
            "codex_historical_verdict": "Darkened red skin & softened lobes -> proceeded toward simulation",
            "expected_color": "matched_or_dark",
            "expected_pass": True,
        },
        {
            "case_id": "attempt-005_isaac",
            "stage": "isaac_sim_render",
            "attempt": "attempt-005",
            "renders": [
                ("isaac_front", obj_run / "attempts/attempt-005/simulator-001/isaac_views/front.png"),
                ("isaac_top", obj_run / "attempts/attempt-005/simulator-001/isaac_views/top.png"),
            ],
            "codex_historical_verdict": "Isaac RTX render looked too dark burgundy, missing warm yellow-red crown -> reworked to attempt-006",
            "expected_color": "too_dark_muted",
            "expected_pass": False,
        },
        {
            "case_id": "attempt-006_isaac",
            "stage": "isaac_sim_render",
            "attempt": "attempt-006",
            "renders": [
                ("isaac_front", obj_run / "attempts/attempt-006/simulator-001/isaac_views/front.png"),
                ("isaac_top", obj_run / "attempts/attempt-006/simulator-001/isaac_views/top.png"),
            ],
            "codex_historical_verdict": "Brightened red + warm mottled crown -> accepted final attempt",
            "expected_color": "matched",
            "expected_pass": True,
        },
        {
            "case_id": "attempt-006_cycles_hero",
            "stage": "blender_final_cycles",
            "attempt": "attempt-006",
            "renders": [
                ("hero_front_left", obj_run / "attempts/attempt-006/hero_front_left.png"),
                ("hero_detail", obj_run / "attempts/attempt-006/hero_detail.png"),
            ],
            "codex_historical_verdict": "Final Cycles render looked washed-out salmon pink (color management) -> tried 7th edit but hit budget limit",
            "expected_color": "too_bright_washed_out",
            "expected_pass": False,
        },
    ]

    out = []
    for c in cases:
        imgs = ref_pair + [(lbl, p) for lbl, p in c["renders"] if p.exists()]
        state = {
            "target_object": "red apple with mottled yellow-red crown and short dark brown stem",
            "render_stage": c["stage"],
            "attempt_id": c["attempt"],
            "required_parts": ["apple body", "brown stem"],
        }
        resp = client.decide(state, object_visual_critic_questions(), images=imgs, tag=f"suite1_{c['case_id']}")
        out.append({
            "case_id": c["case_id"],
            "codex_historical_verdict": c["codex_historical_verdict"],
            "expected_color": c["expected_color"],
            "predicted": {
                "silhouette_score": resp.answers["silhouette_match"].score,
                "color_tone": resp.answers["color_tone_state"].choice,
                "color_conf": resp.answers["color_tone_state"].confidence,
                "color_probs": resp.answers["color_tone_state"].probabilities,
                "detail_score": resp.answers["surface_detail_match"].score,
                "parts_complete_p": resp.answers["parts_complete"].noul,
                "visual_gate": resp.answers["visual_gate"].choice,
                "visual_gate_conf": resp.answers["visual_gate"].confidence,
                "visual_gate_probs": resp.answers["visual_gate"].probabilities,
            },
            "latency_ms": round(resp.latency_ms, 1),
            "response": resp.to_dict(),
        })
    return out


def run_suite_scene_gate(client: DecisionClient, scene_run: Path) -> list[dict[str, Any]]:
    ref_img = scene_run / "references/00.jpg"
    out = []
    for sname, note in [
        ("scene-001", "Physics passed; Codex rebuilt tabletop_background because tabletop look felt approximate."),
        ("scene-003", "Physics passed (4.20 cm drop, bottom 0.748m vs 0.750m, zero late speed); Codex accepted scene-003."),
    ]:
        sdir = scene_run / "scenes" / sname / "runtime-001"
        rr_path = sdir / "runtime_report.json"
        if not rr_path.exists():
            continue
        imgs = [
            ("real_reference_scene", ref_img),
            ("sim_initial_drop", sdir / "scene_0016.png"),
            ("sim_final_settled", sdir / "scene_0299.png"),
        ]
        state = {
            "scene_id": sname,
            "task": "One editable red apple stably resting on the wood-grain tabletop in Isaac Sim PhysX.",
            "physics_summary": _summarize_runtime_report(rr_path),
        }
        resp = client.decide(state, scene_delivery_gate_questions(), images=imgs, tag=f"suite2_{sname}")
        out.append({
            "scene_id": sname,
            "codex_historical_note": note,
            "predicted": {
                "supported_p": resp.answers["object_supported_on_surface"].noul,
                "no_penetration_p": resp.answers["no_interpenetration_or_floating"].noul,
                "no_duplicate_p": resp.answers["no_duplicate_objects"].noul,
                "appearance_score": resp.answers["scene_appearance_match"].score,
                "delivery_decision": resp.answers["delivery_decision"].choice,
                "delivery_conf": resp.answers["delivery_decision"].confidence,
                "delivery_probs": resp.answers["delivery_decision"].probabilities,
            },
            "latency_ms": round(resp.latency_ms, 1),
            "response": resp.to_dict(),
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline JEV / Qwen-VL replay benchmark on Real2Worlds2Real runs")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=REPO_ROOT / "runs" / "2026-12-13_fruits_gpt-6-sol-medium",
        help="Path to a completed run directory under runs/",
    )
    parser.add_argument(
        "--backend",
        choices=["qev_local", "qev_http", "typesafe", "qwen_vl"],
        default="qev_local",
    )
    parser.add_argument("--model", default=None, help="Model path or name override")
    parser.add_argument("--url", default=None, help="Endpoint URL override for qev_http/typesafe/qwen_vl")
    parser.add_argument("--max-image-side", type=int, default=768)
    parser.add_argument("--output", type=Path, default=None, help="Output JSON report path")
    args = parser.parse_args()

    scene_run, obj_run = _find_run_paths(args.run_dir)
    out_path = args.output or (args.run_dir / f"jev_offline_eval_{args.backend}.json")
    log_path = args.run_dir / f"jev_offline_telemetry_{args.backend}.jsonl"

    client = DecisionClient(
        backend=args.backend,
        base_url=args.url,
        model=args.model,
        max_image_side=args.max_image_side,
        log_path=log_path,
    )

    t_all = time.perf_counter()
    print(f"Running offline benchmark: backend={client.backend} model={client.model}")
    print(f"Run dir: {args.run_dir}\n")

    print("[1/4] Suite 3A: Skill & Physics-Kind Router ...")
    s3_router = run_suite_skill_router(client, scene_run)
    print(f"  accuracy={s3_router['accuracy']*100:.1f}%  latency={s3_router['response']['latency_ms']:.0f}ms")
    for k, ok in s3_router["checks"].items():
        ans = s3_router["response"]["answers"][k]
        print(f"    {k:34s}: ok={str(ok):5s}  raw={ans}")

    print("\n[2/4] Suite 3B: Reference Keyframe Quality Scoring ...")
    s3_kf = run_suite_keyframe_scoring(client, scene_run)
    for row in s3_kf:
        print(f"  frame {row['frame_id']}: score={row['frame_utility_score']:.2f}/5  visible_p={row['target_clearly_visible_p']:.3f}  ({row['latency_ms']:.0f}ms)")

    print("\n[3/4] Suite 1: Object Visual Critic (attempt-001 .. attempt-006) ...")
    s1_obj = run_suite_object_critic(client, scene_run, obj_run)
    for row in s1_obj:
        p = row["predicted"]
        print(
            f"  {row['case_id']:24s} | sil={p['silhouette_score']:.2f} det={p['detail_score']:.2f} "
            f"parts={p['parts_complete_p']:.2f} | color={p['color_tone']} ({p['color_conf']:.2f}) "
            f"| gate={p['visual_gate']} ({p['visual_gate_conf']:.2f}) | {row['latency_ms']:.0f}ms"
        )
        print(f"     Codex history: {row['codex_historical_verdict']}")

    print("\n[4/4] Suite 2: Scene Delivery Gate (scene-001 vs scene-003) ...")
    s2_scene = run_suite_scene_gate(client, scene_run)
    for row in s2_scene:
        p = row["predicted"]
        print(
            f"  {row['scene_id']:10s} | sup={p['supported_p']:.3f} no_pen={p['no_penetration_p']:.3f} "
            f"no_dup={p['no_duplicate_p']:.3f} app={p['appearance_score']:.2f}/5 "
            f"| decision={p['delivery_decision']} ({p['delivery_conf']:.2f}) | {row['latency_ms']:.0f}ms"
        )
        print(f"     Codex history: {row['codex_historical_note']}")

    total_s = time.perf_counter() - t_all
    report = {
        "backend": client.backend,
        "model": client.model,
        "run_dir": str(args.run_dir),
        "total_wall_seconds": round(total_s, 2),
        "suite3_skill_router": s3_router,
        "suite3_keyframe_scoring": s3_kf,
        "suite1_object_visual_critic": s1_obj,
        "suite2_scene_delivery_gate": s2_scene,
    }
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark report to: {out_path} (total wall: {total_s:.1f}s)")


if __name__ == "__main__":
    main()
