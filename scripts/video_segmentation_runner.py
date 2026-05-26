#!/usr/bin/env python3
"""Run SAM 3.1 VOS from a text or box prompt and save masks/overlays.

This script is intentionally small and operational:

Single GPU:
    python scripts/video_segmentation_runner.py --video assets/videos/bedroom.mp4 --prompt bed

Four GPUs:
    torchrun --standalone --nproc_per_node=4 scripts/video_segmentation_runner.py \
        --video assets/videos/bedroom.mp4 --prompt bed
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.distributed as dist


MASK_COLORS = np.array(
    [
        (234, 67, 53),
        (66, 133, 244),
        (52, 168, 83),
        (251, 188, 5),
        (171, 71, 188),
        (0, 172, 193),
        (255, 112, 67),
        (124, 179, 66),
        (92, 107, 192),
        (240, 98, 146),
        (0, 150, 136),
        (158, 158, 158),
    ],
    dtype=np.uint8,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SAM 3.1 video object segmentation runner"
    )
    parser.add_argument(
        "--video",
        default="assets/videos/bedroom.mp4",
        help="Video file or frame directory accepted by SAM3 start_session.",
    )
    parser.add_argument("--prompt", default="bed", help="Text prompt for SAM3.1.")
    parser.add_argument(
        "--prompt-type",
        choices=("text", "box"),
        default="text",
        help="Prompt mode for add_prompt.",
    )
    parser.add_argument(
        "--box-prompt-file",
        default=None,
        help="Text file containing one xywh box, either pixels or normalized coordinates.",
    )
    parser.add_argument(
        "--box",
        default=None,
        help="One xywh box, either pixels or normalized coordinates, e.g. '160,403,520,389'.",
    )
    parser.add_argument("--frame-idx", type=int, default=0, help="Prompt frame index.")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=8,
        help="Maximum propagated frames to save. Use 0 for add_prompt only, -1 for the whole sequence.",
    )
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=1,
        help="Run SAM3 on every Nth frame by first materializing a sampled frame directory.",
    )
    parser.add_argument(
        "--direction",
        choices=("forward", "backward", "both"),
        default="forward",
        help="Propagation direction.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Result directory. Defaults to /home/private/wangym/runs/sam3/<timestamp>_<prompt>.",
    )
    parser.add_argument(
        "--offload-video-to-cpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep decoded video frames on CPU to reduce GPU memory pressure.",
    )
    parser.add_argument(
        "--async-loading-frames",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable async frame loading in the predictor.",
    )
    parser.add_argument(
        "--use-batched-grounding",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable detector batched grounding. Keep disabled for V100 multi-GPU runs.",
    )
    parser.add_argument("--batched-grounding-batch-size", type=int, default=1)
    parser.add_argument("--postprocess-batch-size", type=int, default=1)
    parser.add_argument("--max-num-objects", type=int, default=16)
    parser.add_argument("--multiplex-count", type=int, default=16)
    parser.add_argument("--output-prob-thresh", type=float, default=0.5)
    parser.add_argument("--checkpoint", default=None, help="Optional local checkpoint path.")
    parser.add_argument(
        "--use-fa3",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use FlashAttention 3 when available. V100 should keep this disabled.",
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable torch.compile. Keep disabled for smoke tests and V100 compatibility.",
    )
    parser.add_argument(
        "--session-id",
        default=None,
        help="Optional fixed session id. Auto-broadcast from rank 0 in distributed mode.",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=30.0,
        help="Refuse to start unless each participating GPU has at least this much free memory. Use 0 to disable.",
    )
    return parser.parse_args()


def dist_info() -> Tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return rank, world_size, local_rank


def setup_device() -> Tuple[int, int, int]:
    rank, world_size, local_rank = dist_info()
    if torch.cuda.is_available():
        if world_size > 1:
            torch.cuda.set_device(local_rank)
        else:
            torch.cuda.set_device(0)

    if world_size > 1 and not dist.is_initialized():
        timeout = dt.timedelta(seconds=int(os.environ.get("SAM3_COLLECTIVE_OP_TIMEOUT_SEC", "180")))
        dist.init_process_group(backend="nccl", init_method="env://", timeout=timeout)
        warmup = torch.ones(1, device=f"cuda:{local_rank}")
        dist.all_reduce(warmup)
    return rank, world_size, local_rank


def cleanup_dist() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def is_main(rank: int) -> bool:
    return rank == 0


def check_min_free_memory(
    min_free_gb: float, rank: int, world_size: int, local_rank: int
) -> bool:
    if min_free_gb <= 0 or not torch.cuda.is_available():
        return True

    free_bytes, total_bytes = torch.cuda.mem_get_info()
    payload = {
        "rank": rank,
        "local_rank": local_rank,
        "free_gb": free_bytes / (1024**3),
        "total_gb": total_bytes / (1024**3),
    }
    all_payloads = [None for _ in range(world_size)]
    if world_size > 1:
        dist.all_gather_object(all_payloads, payload)
    else:
        all_payloads[0] = payload

    ok = all(item["free_gb"] >= min_free_gb for item in all_payloads)
    if rank == 0:
        for item in all_payloads:
            print(
                "[rank 0] gpu preflight: "
                f"rank={item['rank']} local_rank={item['local_rank']} "
                f"free={item['free_gb']:.2f}GB total={item['total_gb']:.2f}GB "
                f"required={min_free_gb:.2f}GB"
            )
        if not ok:
            print(
                "[rank 0] refusing to start because at least one participating GPU "
                "does not have enough free memory"
            )
    return ok


def broadcast_session_id(session_id: Optional[str], rank: int, world_size: int) -> str:
    if world_size == 1:
        return session_id or f"arseg-{uuid.uuid4().hex}"

    payload = [session_id or f"arseg-{uuid.uuid4().hex}" if rank == 0 else None]
    dist.broadcast_object_list(payload, src=0)
    return str(payload[0])


def default_output_dir(prompt: str) -> Path:
    safe_prompt = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in prompt)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("/home/private/wangym/runs/sam3") / f"{stamp}_{safe_prompt}"


def barrier_if_needed(world_size: int) -> None:
    if world_size > 1:
        dist.barrier()


def to_numpy(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def to_jsonable(value: Any) -> Any:
    if value is None:
        return None
    if torch.is_tensor(value):
        return to_jsonable(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


class FrameReader:
    def __init__(self, video: str):
        self.path = Path(video)
        self.cap: Optional[cv2.VideoCapture] = None
        self.frames: Optional[List[Path]] = None
        if self.path.is_dir():
            suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            self.frames = sorted(
                path for path in self.path.iterdir() if path.suffix.lower() in suffixes
            )
            if not self.frames:
                raise FileNotFoundError(f"No image frames found in {self.path}")
        else:
            self.cap = cv2.VideoCapture(str(self.path))
            if not self.cap.isOpened():
                raise FileNotFoundError(f"Cannot open video: {self.path}")

    def read_rgb(self, frame_idx: int) -> np.ndarray:
        if self.frames is not None:
            if frame_idx < 0 or frame_idx >= len(self.frames):
                raise IndexError(f"Frame index {frame_idx} out of range")
            bgr = cv2.imread(str(self.frames[frame_idx]), cv2.IMREAD_COLOR)
        else:
            assert self.cap is not None
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, bgr = self.cap.read()
            if not ok:
                raise IndexError(f"Cannot read frame {frame_idx} from {self.path}")
        if bgr is None:
            raise RuntimeError(f"Failed to decode frame {frame_idx}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


def image_files(frame_dir: Path) -> List[Path]:
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(path for path in frame_dir.iterdir() if path.suffix.lower() in suffixes)


def read_resource_size(resource_path: str) -> Tuple[int, int]:
    path = Path(resource_path)
    if path.is_dir():
        frames = image_files(path)
        if not frames:
            raise FileNotFoundError(f"No image frames found in {path}")
        bgr = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to decode first frame in {path}")
        height, width = bgr.shape[:2]
        return width, height

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Cannot read video size from {path}")
    return width, height


def extract_sampled_frames(source: str, sample_dir: Path, frame_stride: int) -> List[int]:
    sample_dir.mkdir(parents=True, exist_ok=True)
    for old_file in sample_dir.glob("*.jpg"):
        old_file.unlink()

    source_path = Path(source)
    sample_map: List[int] = []
    write_params = [int(cv2.IMWRITE_JPEG_QUALITY), 95]
    sample_idx = 0

    if source_path.is_dir():
        frames = image_files(source_path)
        for original_idx, frame_path in enumerate(frames):
            if original_idx % frame_stride != 0:
                continue
            bgr = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"Failed to decode frame {frame_path}")
            cv2.imwrite(str(sample_dir / f"{sample_idx:06d}.jpg"), bgr, write_params)
            sample_map.append(original_idx)
            sample_idx += 1
    else:
        cap = cv2.VideoCapture(str(source_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {source_path}")
        original_idx = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if original_idx % frame_stride == 0:
                cv2.imwrite(str(sample_dir / f"{sample_idx:06d}.jpg"), bgr, write_params)
                sample_map.append(original_idx)
                sample_idx += 1
            original_idx += 1
        cap.release()

    if not sample_map:
        raise RuntimeError(f"No sampled frames were produced from {source}")

    with (sample_dir / "sample_map.json").open("w", encoding="utf-8") as f:
        json.dump({"frame_stride": frame_stride, "original_frame_indices": sample_map}, f)
    return sample_map


def prepare_resource(
    video: str, output_dir: Path, frame_stride: int, rank: int, world_size: int
) -> Tuple[str, List[int]]:
    if frame_stride < 1:
        raise ValueError("--frame-stride must be >= 1")
    if frame_stride == 1:
        return video, []

    sample_dir = output_dir / f"sampled_frames_stride_{frame_stride}"
    if rank == 0:
        sample_map = extract_sampled_frames(video, sample_dir, frame_stride)
        print(
            f"[rank 0] sampled {len(sample_map)} frames from {video} "
            f"with stride={frame_stride} into {sample_dir}"
        )
    barrier_if_needed(world_size)

    with (sample_dir / "sample_map.json").open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return str(sample_dir), [int(x) for x in payload["original_frame_indices"]]


def parse_box_text(text: str) -> List[float]:
    parts = text.replace(",", " ").split()
    if len(parts) != 4:
        raise ValueError(f"Expected 4 box values in xywh format, got: {text!r}")
    return [float(part) for part in parts]


def resolve_box_prompt(args: argparse.Namespace, resource_path: str) -> Dict[str, Any]:
    if args.prompt_type != "box":
        return {}
    if args.box:
        box_values = parse_box_text(args.box)
    elif args.box_prompt_file:
        box_values = parse_box_text(Path(args.box_prompt_file).read_text(encoding="utf-8"))
    else:
        raise ValueError("--prompt-type box requires --box or --box-prompt-file")

    width, height = read_resource_size(resource_path)
    is_normalized = all(0.0 <= value <= 1.0 for value in box_values)
    if is_normalized:
        norm_box = box_values
        pixel_box = [
            box_values[0] * width,
            box_values[1] * height,
            box_values[2] * width,
            box_values[3] * height,
        ]
    else:
        x, y, w, h = box_values
        norm_box = [x / width, y / height, w / width, h / height]
        pixel_box = box_values

    if not all(0.0 <= value <= 1.0 for value in norm_box):
        raise ValueError(
            f"Box is outside normalized image bounds after conversion: {norm_box}"
        )
    return {
        "pixel_xywh": pixel_box,
        "normalized_xywh": norm_box,
        "image_size": [width, height],
    }


def normalize_masks(outputs: Dict[str, Any]) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray]:
    obj_ids_np = to_numpy(outputs.get("out_obj_ids"))
    masks_np = to_numpy(outputs.get("out_binary_masks"))
    boxes_np = to_numpy(outputs.get("out_boxes_xywh"))
    probs_np = to_numpy(outputs.get("out_probs"))

    obj_ids = [] if obj_ids_np is None else [int(x) for x in obj_ids_np.reshape(-1)]
    if masks_np is None:
        masks_np = np.zeros((0, 1, 1), dtype=bool)
    if masks_np.ndim == 4 and masks_np.shape[1] == 1:
        masks_np = masks_np[:, 0]
    if masks_np.ndim == 2:
        masks_np = masks_np[None, ...]
    masks_np = masks_np.astype(bool, copy=False)

    if boxes_np is None:
        boxes_np = np.zeros((len(obj_ids), 4), dtype=np.float32)
    if probs_np is None:
        probs_np = np.zeros((len(obj_ids),), dtype=np.float32)
    return obj_ids, masks_np, boxes_np, probs_np


def resize_mask(mask: np.ndarray, frame_shape: Tuple[int, int]) -> np.ndarray:
    h, w = frame_shape
    if mask.shape == (h, w):
        return mask
    resized = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    return resized.astype(bool)


def render_overlay(frame_rgb: np.ndarray, obj_ids: List[int], masks: np.ndarray) -> np.ndarray:
    overlay = frame_rgb.copy().astype(np.float32)
    h, w = frame_rgb.shape[:2]
    for index, obj_id in enumerate(obj_ids):
        if index >= masks.shape[0]:
            continue
        mask = resize_mask(masks[index], (h, w))
        if not mask.any():
            continue
        color = MASK_COLORS[obj_id % len(MASK_COLORS)].astype(np.float32)
        overlay[mask] = overlay[mask] * 0.55 + color * 0.45
    return np.clip(overlay, 0, 255).astype(np.uint8)


def save_frame_outputs(
    output_dir: Path,
    frame_reader: FrameReader,
    frame_idx: int,
    outputs: Dict[str, Any],
    source: str,
    original_frame_idx: Optional[int] = None,
) -> Dict[str, Any]:
    obj_ids, masks, boxes, probs = normalize_masks(outputs)
    frame_rgb = frame_reader.read_rgb(frame_idx)
    frame_h, frame_w = frame_rgb.shape[:2]

    masks_dir = output_dir / "masks"
    overlays_dir = output_dir / "overlays"
    masks_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir.mkdir(parents=True, exist_ok=True)

    saved_masks = []
    for index, obj_id in enumerate(obj_ids):
        if index >= masks.shape[0]:
            continue
        mask = resize_mask(masks[index], (frame_h, frame_w))
        mask_path = masks_dir / f"frame_{frame_idx:06d}_obj_{obj_id:03d}.png"
        cv2.imwrite(str(mask_path), (mask.astype(np.uint8) * 255))
        saved_masks.append(str(mask_path))

    overlay_rgb = render_overlay(frame_rgb, obj_ids, masks)
    overlay_path = overlays_dir / f"frame_{frame_idx:06d}.png"
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))

    return {
        "frame_index": frame_idx,
        "original_frame_index": original_frame_idx,
        "source": source,
        "object_ids": obj_ids,
        "mask_count": len(saved_masks),
        "boxes_xywh": to_jsonable(boxes),
        "probs": to_jsonable(probs),
        "overlay": str(overlay_path),
        "masks": saved_masks,
    }


def git_revision() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def configure_model_runtime(predictor: Any, args: argparse.Namespace) -> None:
    model = predictor.model
    model.use_batched_grounding = args.use_batched_grounding
    model.batched_grounding_batch_size = args.batched_grounding_batch_size
    model.postprocess_batch_size = args.postprocess_batch_size


def build_predictor(args: argparse.Namespace) -> Any:
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    return build_sam3_multiplex_video_predictor(
        checkpoint_path=args.checkpoint,
        max_num_objects=args.max_num_objects,
        multiplex_count=args.multiplex_count,
        use_fa3=args.use_fa3,
        compile=args.compile,
        warm_up=False,
        async_loading_frames=args.async_loading_frames,
    )


def build_add_prompt_request(
    args: argparse.Namespace, session_id: str, box_prompt: Dict[str, Any]
) -> Dict[str, Any]:
    request = {
        "type": "add_prompt",
        "session_id": session_id,
        "frame_index": args.frame_idx,
        "output_prob_thresh": args.output_prob_thresh,
    }
    if args.prompt_type == "text":
        request["text"] = args.prompt
    elif args.prompt_type == "box":
        request["bounding_boxes"] = [box_prompt["normalized_xywh"]]
        request["bounding_box_labels"] = [1]
    else:
        raise ValueError(f"Unsupported prompt type: {args.prompt_type}")
    return request


def original_frame_index(sample_map: List[int], frame_idx: int) -> Optional[int]:
    if not sample_map:
        return None
    if frame_idx < 0 or frame_idx >= len(sample_map):
        return None
    return sample_map[frame_idx]


def main() -> int:
    args = parse_args()
    rank, world_size, local_rank = setup_device()
    if not check_min_free_memory(args.min_free_gb, rank, world_size, local_rank):
        cleanup_dist()
        return 2

    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(args.prompt)
    session_id = broadcast_session_id(args.session_id, rank, world_size)
    predictor = None
    frame_reader: Optional[FrameReader] = None
    saved_frames: List[Dict[str, Any]] = []
    saved_frame_indices: set[int] = set()
    resource_path = args.video
    sample_map: List[int] = []
    box_prompt: Dict[str, Any] = {}

    try:
        if is_main(rank):
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "masks").mkdir(exist_ok=True)
            (output_dir / "overlays").mkdir(exist_ok=True)

        barrier_if_needed(world_size)
        resource_path, sample_map = prepare_resource(
            args.video, output_dir, args.frame_stride, rank, world_size
        )
        box_prompt = resolve_box_prompt(args, resource_path)

        if is_main(rank):
            frame_reader = FrameReader(resource_path)
            print(
                f"[rank 0] output_dir={output_dir} world_size={world_size} "
                f"device=cuda:{local_rank if torch.cuda.is_available() else 'cpu'}"
            )
            if box_prompt:
                print(
                    "[rank 0] box_prompt normalized_xywh="
                    f"{box_prompt['normalized_xywh']} pixel_xywh={box_prompt['pixel_xywh']}"
                )

        predictor = build_predictor(args)
        configure_model_runtime(predictor, args)

        start_request = {
            "type": "start_session",
            "resource_path": resource_path,
            "session_id": session_id,
            "offload_video_to_cpu": args.offload_video_to_cpu,
        }
        predictor.handle_request(start_request)

        add_response = predictor.handle_request(
            build_add_prompt_request(args, session_id, box_prompt)
        )
        if is_main(rank) and frame_reader is not None:
            add_frame_idx = int(add_response["frame_index"])
            saved_frames.append(
                save_frame_outputs(
                    output_dir,
                    frame_reader,
                    add_frame_idx,
                    add_response.get("outputs", {}),
                    source="add_prompt",
                    original_frame_idx=original_frame_index(sample_map, add_frame_idx),
                )
            )
            saved_frame_indices.add(add_frame_idx)

        if args.max_frames != 0:
            stream_request = {
                "type": "propagate_in_video",
                "session_id": session_id,
                "propagation_direction": args.direction,
                "start_frame_index": args.frame_idx,
                "max_frame_num_to_track": None if args.max_frames < 0 else args.max_frames,
                "output_prob_thresh": args.output_prob_thresh,
            }
            for response in predictor.handle_stream_request(stream_request):
                if not is_main(rank) or frame_reader is None:
                    continue
                frame_idx = int(response["frame_index"])
                if frame_idx in saved_frame_indices:
                    continue
                saved_frames.append(
                    save_frame_outputs(
                        output_dir,
                        frame_reader,
                        frame_idx,
                        response.get("outputs", {}),
                        source="propagate",
                        original_frame_idx=original_frame_index(sample_map, frame_idx),
                    )
                )
                saved_frame_indices.add(frame_idx)

        if is_main(rank):
            meta = {
                "video": args.video,
                "resource_path": resource_path,
                "prompt": args.prompt,
                "prompt_type": args.prompt_type,
                "box_prompt": box_prompt,
                "frame_idx": args.frame_idx,
                "frame_stride": args.frame_stride,
                "direction": args.direction,
                "max_frames": args.max_frames,
                "output_dir": str(output_dir),
                "session_id": session_id,
                "world_size": world_size,
                "git_revision": git_revision(),
                "runtime": {
                    "torch": torch.__version__,
                    "cuda_available": torch.cuda.is_available(),
                    "cuda_device_count": torch.cuda.device_count(),
                    "use_fa3": args.use_fa3,
                    "compile": args.compile,
                    "offload_video_to_cpu": args.offload_video_to_cpu,
                    "use_batched_grounding": args.use_batched_grounding,
                    "batched_grounding_batch_size": args.batched_grounding_batch_size,
                    "postprocess_batch_size": args.postprocess_batch_size,
                },
                "frames": saved_frames,
            }
            with (output_dir / "meta.json").open("w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
            print(
                f"[rank 0] saved {len(saved_frames)} frame records, "
                f"{sum(item['mask_count'] for item in saved_frames)} masks"
            )
            print(f"[rank 0] meta={output_dir / 'meta.json'}")

        return 0
    finally:
        if predictor is not None:
            try:
                predictor.handle_request(
                    {
                        "type": "close_session",
                        "session_id": session_id,
                        "run_gc_collect": True,
                    }
                )
            except Exception as exc:
                if is_main(rank):
                    print(f"[rank 0] warning: close_session failed: {exc}")
        if frame_reader is not None:
            frame_reader.close()
        cleanup_dist()


if __name__ == "__main__":
    raise SystemExit(main())
