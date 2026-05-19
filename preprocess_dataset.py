# # # preprocess_dataset.py

# # import os
# # import torch
# # import numpy as np

# # from decord import VideoReader, cpu
# # from tqdm import tqdm

# # # =====================================================
# # # CONFIG
# # # =====================================================

# # ROOT_DIR = "UCF_Split"

# # OUTPUT_DIR = "CachedDataset"

# # NUM_FRAMES = 16

# # SIZE = 112

# # # =====================================================
# # # PROCESS VIDEO
# # # =====================================================

# # def process_video(video_path):

# #     vr = VideoReader(video_path, ctx=cpu(0))

# #     total_frames = len(vr)

# #     # uniformly sample frames
# #     indices = np.linspace(
# #         0,
# #         total_frames - 1,
# #         NUM_FRAMES
# #     ).astype(int)

# #     frames = vr.get_batch(indices).asnumpy()

# #     # resize
# #     import cv2

# #     resized = []

# #     for frame in frames:

# #         frame = cv2.resize(frame, (SIZE, SIZE))

# #         resized.append(frame)

# #     frames = np.array(resized)

# #     # normalize
# #     frames = frames.astype(np.float32) / 255.0

# #     # T H W C -> C T H W
# #     frames = torch.tensor(frames).permute(3,0,1,2)

# #     return frames

# # # =====================================================
# # # MAIN
# # # =====================================================

# # for split in ["Train", "Test"]:

# #     split_dir = os.path.join(ROOT_DIR, split)

# #     for class_name in sorted(os.listdir(split_dir)):

# #         class_dir = os.path.join(split_dir, class_name)

# #         out_dir = os.path.join(
# #             OUTPUT_DIR,
# #             split,
# #             class_name
# #         )

# #         os.makedirs(out_dir, exist_ok=True)

# #         videos = [
# #             v for v in os.listdir(class_dir)
# #             if v.endswith(".mp4")
# #         ]

# #         print(f"\n{split} | {class_name}")
# #         print(f"Videos: {len(videos)}")

# #         for video in tqdm(videos):

# #             video_path = os.path.join(class_dir, video)

# #             tensor = process_video(video_path)

# #             save_name = os.path.splitext(video)[0] + ".pt"

# #             save_path = os.path.join(out_dir, save_name)

# #             torch.save(tensor, save_path)

# # print("\nDataset caching complete.")

# # =====================================================
# # preprocess_dataset.py
# # Improved Video Preprocessing Pipeline
# # =====================================================

# import os
# import cv2
# import torch
# import random
# import numpy as np

# from decord import VideoReader, cpu
# from tqdm import tqdm

# # =====================================================
# # CONFIG
# # =====================================================

# ROOT_DIR = "UCF_Split"

# OUTPUT_DIR = "CachedDataset"

# NUM_FRAMES = 32

# SIZE = 112

# CLIPS_PER_VIDEO = 3

# VIDEO_EXTENSIONS = (
#     ".mp4",
#     ".avi",
#     ".mov"
# )

# # =====================================================
# # SEED
# # =====================================================

# random.seed(42)

# np.random.seed(42)

# torch.manual_seed(42)

# # =====================================================
# # PROCESS VIDEO
# # =====================================================

# def process_video(video_path):

#     vr = VideoReader(
#         video_path,
#         ctx=cpu(0)
#     )

#     total_frames = len(vr)

#     # =================================================
#     # MIN FRAME CHECK
#     # =================================================

#     if total_frames < NUM_FRAMES:

#         raise ValueError(
#             f"Too few frames: {total_frames}"
#         )

#     # =================================================
#     # RANDOMIZED TEMPORAL SAMPLING
#     # =================================================

#     segments = np.linspace(
#         0,
#         total_frames,
#         NUM_FRAMES + 1
#     ).astype(int)

#     indices = []

#     for i in range(NUM_FRAMES):

#         start = segments[i]

#         end = max(
#             segments[i + 1],
#             start + 1
#         )

#         idx = np.random.randint(
#             start,
#             end
#         )

#         indices.append(idx)

#     # =================================================
#     # LOAD FRAMES
#     # =================================================

#     frames = vr.get_batch(indices).asnumpy()

#     resized = []

#     for frame in frames:

#         # =================================================
#         # FORCE RGB CONSISTENCY
#         # =================================================

#         frame = cv2.cvtColor(
#             frame,
#             cv2.COLOR_BGR2RGB
#         )

#         # =================================================
#         # ASPECT RATIO PRESERVING RESIZE
#         # =================================================

#         h, w = frame.shape[:2]

#         scale = SIZE / min(h, w)

#         new_w = int(w * scale)

#         new_h = int(h * scale)

#         frame = cv2.resize(
#             frame,
#             (new_w, new_h)
#         )

#         # =================================================
#         # CENTER CROP
#         # =================================================

#         start_x = (new_w - SIZE) // 2

#         start_y = (new_h - SIZE) // 2

#         frame = frame[
#             start_y:start_y + SIZE,
#             start_x:start_x + SIZE
#         ]

#         resized.append(frame)

#     # =================================================
#     # TO NUMPY
#     # =================================================

#     frames = np.array(resized)

#     # =================================================
#     # NORMALIZE [0,1]
#     # =================================================

#     frames = frames.astype(np.float32) / 255.0

#     # =================================================
#     # T H W C -> C T H W
#     # =================================================

#     frames = torch.tensor(
#         frames
#     ).permute(3,0,1,2)

#     return frames

# # =====================================================
# # MAIN
# # =====================================================

# for split in ["Train", "Test"]:

#     split_dir = os.path.join(
#         ROOT_DIR,
#         split
#     )

#     for class_name in sorted(os.listdir(split_dir)):

#         class_dir = os.path.join(
#             split_dir,
#             class_name
#         )

#         out_dir = os.path.join(
#             OUTPUT_DIR,
#             split,
#             class_name
#         )

#         os.makedirs(
#             out_dir,
#             exist_ok=True
#         )

#         # =================================================
#         # VIDEO LIST
#         # =================================================

#         videos = [
#             v for v in os.listdir(class_dir)
#             if v.lower().endswith(
#                 VIDEO_EXTENSIONS
#             )
#         ]

#         print(f"\n{split} | {class_name}")

#         print(f"Videos: {len(videos)}")

#         # =================================================
#         # PROCESS VIDEOS
#         # =================================================

#         for video in tqdm(videos):

#             video_path = os.path.join(
#                 class_dir,
#                 video
#             )

#             try:

#                 # =========================================
#                 # MULTI-CLIP GENERATION
#                 # =========================================

#                 for clip_idx in range(
#                     CLIPS_PER_VIDEO
#                 ):

#                     tensor = process_video(
#                         video_path
#                     )

#                     save_name = (
#                         f"{os.path.splitext(video)[0]}"
#                         f"_clip{clip_idx}.pt"
#                     )

#                     save_path = os.path.join(
#                         out_dir,
#                         save_name
#                     )

#                     torch.save(
#                         tensor,
#                         save_path
#                     )

#             except Exception as e:

#                 print(
#                     f"\nFailed: {video}"
#                 )

#                 print(e)

# print("\nDataset caching complete.")












# =====================================================
# preprocess_dataset.py
# FINAL STABLE SMALL-DATASET VERSION
# =====================================================

import os
import cv2
import torch
import random
import numpy as np

from decord import VideoReader, cpu
from tqdm import tqdm

# =====================================================
# CONFIG
# =====================================================

ROOT_DIR = "UCF_Split"

OUTPUT_DIR = "CachedDataset"

NUM_FRAMES = 64

SIZE = 112

# -----------------------------------------------------
# REDUCED FOR SMALL DATASET
# -----------------------------------------------------

CLIPS_PER_VIDEO = 3

MIN_CLIP_DISTANCE = NUM_FRAMES * 2

VIDEO_EXTENSIONS = (
    ".mp4",
    ".avi",
    ".mov"
)

# =====================================================
# SEED
# =====================================================

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

# =====================================================
# NORMALIZATION
# =====================================================

MEAN = torch.tensor(
    [0.43216, 0.394666, 0.37645]
).view(3,1,1,1)

STD = torch.tensor(
    [0.22803, 0.22145, 0.216989]
).view(3,1,1,1)

# =====================================================
# MOTION WINDOW EXTRACTION
# =====================================================

def get_motion_windows(vr, total_frames):

    preview_stride = 2

    preview_frames = []

    # -------------------------------------------------
    # PREVIEW FRAMES
    # -------------------------------------------------

    for i in range(
        0,
        total_frames,
        preview_stride
    ):

        try:

            frame = vr[i].asnumpy()

            gray = cv2.cvtColor(
                frame,
                cv2.COLOR_RGB2GRAY
            )

            preview_frames.append(gray)

        except:
            continue

    # -------------------------------------------------
    # TOO SHORT
    # -------------------------------------------------

    if len(preview_frames) < 2:

        return [0]

    # -------------------------------------------------
    # MOTION SCORES
    # -------------------------------------------------

    motion_scores = []

    for i in range(1, len(preview_frames)):

        diff = cv2.absdiff(
            preview_frames[i-1],
            preview_frames[i]
        )

        # ---------------------------------------------
        # THRESHOLDED MOTION
        # ---------------------------------------------

        _, thresh = cv2.threshold(
            diff,
            25,
            255,
            cv2.THRESH_BINARY
        )

        score = np.sum(thresh > 0)

        motion_scores.append(score)

    # -------------------------------------------------
    # WINDOW SEARCH
    # -------------------------------------------------

    window_size = NUM_FRAMES // preview_stride

    candidate_windows = []

    for i in range(

        max(
            1,
            len(motion_scores) - window_size
        )
    ):

        score = np.mean(

            motion_scores[
                i:i+window_size
            ]
        )

        candidate_windows.append(
            (score, i)
        )

    # -------------------------------------------------
    # SORT BEST WINDOWS
    # -------------------------------------------------

    candidate_windows.sort(
        reverse=True,
        key=lambda x: x[0]
    )

    selected_starts = []

    used_regions = []

    # -------------------------------------------------
    # DIVERSE REGIONS
    # -------------------------------------------------

    for score, start_idx in candidate_windows:

        start_frame = (
            start_idx * preview_stride
        )

        too_close = False

        for prev in used_regions:

            if abs(start_frame - prev) < MIN_CLIP_DISTANCE:

                too_close = True
                break

        if too_close:
            continue

        used_regions.append(start_frame)

        selected_starts.append(start_frame)

        if len(selected_starts) >= CLIPS_PER_VIDEO:
            break

    # -------------------------------------------------
    # FALLBACK
    # -------------------------------------------------

    if len(selected_starts) == 0:

        selected_starts = [0]

    return selected_starts

# =====================================================
# PROCESS CLIP
# =====================================================

def process_clip(vr, start_frame):

    total_frames = len(vr)

    # -------------------------------------------------
    # RANDOM OFFSET
    # -------------------------------------------------

    offset = random.randint(-8, 8)

    start_frame = max(
        0,
        min(
            start_frame + offset,
            max(
                0,
                total_frames - NUM_FRAMES
            )
        )
    )

    end_frame = min(
        start_frame + NUM_FRAMES,
        total_frames
    )

    indices = np.linspace(
        start_frame,
        end_frame - 1,
        NUM_FRAMES
    ).astype(int)

    # -------------------------------------------------
    # LOAD FRAMES
    # -------------------------------------------------

    try:

        frames = vr.get_batch(indices).asnumpy()

    except:

        return None

    processed = []

    # =================================================
    # ONLY SAFE AUGMENTATION
    # =================================================

    do_flip = random.random() < 0.5

    # -------------------------------------------------
    # PROCESS FRAMES
    # -------------------------------------------------

    for frame in frames:

        if frame is None:
            continue

        # =============================================
        # HORIZONTAL FLIP
        # =============================================

        if do_flip:

            frame = cv2.flip(frame, 1)

        # =============================================
        # RESIZE
        # =============================================

        h, w = frame.shape[:2]

        scale = SIZE / min(h, w)

        new_w = int(w * scale)

        new_h = int(h * scale)

        frame = cv2.resize(
            frame,
            (new_w, new_h)
        )

        # =============================================
        # CENTER CROP
        # =============================================

        start_x = (new_w - SIZE) // 2

        start_y = (new_h - SIZE) // 2

        frame = frame[
            start_y:start_y+SIZE,
            start_x:start_x+SIZE
        ]

        processed.append(frame)

    # -------------------------------------------------
    # EMPTY CHECK
    # -------------------------------------------------

    if len(processed) == 0:

        return None

    # -------------------------------------------------
    # TO NUMPY
    # -------------------------------------------------

    frames = np.array(processed)

    # -------------------------------------------------
    # NORMALIZE TO [0,1]
    # -------------------------------------------------

    frames = frames.astype(
        np.float32
    ) / 255.0

    # -------------------------------------------------
    # T H W C -> C T H W
    # -------------------------------------------------

    frames = torch.tensor(
        frames
    ).permute(3,0,1,2)

    # -------------------------------------------------
    # PAD SHORT CLIPS
    # -------------------------------------------------

    if frames.shape[1] < NUM_FRAMES:

        repeat_count = (
            NUM_FRAMES - frames.shape[1]
        )

        last_frame = frames[:, -1:].repeat(
            1,
            repeat_count,
            1,
            1
        )

        frames = torch.cat(
            [frames, last_frame],
            dim=1
        )

    # -------------------------------------------------
    # FINAL NORMALIZATION
    # -------------------------------------------------

    frames = (frames - MEAN) / STD

    return frames

# =====================================================
# PROCESS VIDEO
# =====================================================

def process_video(video_path):

    try:

        vr = VideoReader(
            video_path,
            ctx=cpu(0)
        )

    except:

        return None

    total_frames = len(vr)

    if total_frames < NUM_FRAMES:

        return None

    # -------------------------------------------------
    # MOTION REGIONS
    # -------------------------------------------------

    clip_starts = get_motion_windows(
        vr,
        total_frames
    )

    clips = []

    for start_frame in clip_starts:

        clip = process_clip(
            vr,
            start_frame
        )

        if clip is None:
            continue

        clips.append(clip)

    if len(clips) == 0:

        return None

    return clips

# =====================================================
# MAIN
# =====================================================

for split in ["Train", "Test"]:

    split_dir = os.path.join(
        ROOT_DIR,
        split
    )

    for class_name in sorted(os.listdir(split_dir)):

        class_dir = os.path.join(
            split_dir,
            class_name
        )

        if not os.path.isdir(class_dir):
            continue

        out_dir = os.path.join(
            OUTPUT_DIR,
            split,
            class_name
        )

        os.makedirs(
            out_dir,
            exist_ok=True
        )

        # -------------------------------------------------
        # VIDEO LIST
        # -------------------------------------------------

        videos = [

            v for v in os.listdir(class_dir)

            if v.lower().endswith(
                VIDEO_EXTENSIONS
            )
        ]

        print(f"\n{split} | {class_name}")
        print(f"Videos: {len(videos)}")

        # -------------------------------------------------
        # PROCESS VIDEOS
        # -------------------------------------------------

        for video in tqdm(videos):

            video_path = os.path.join(
                class_dir,
                video
            )

            try:

                clips = process_video(
                    video_path
                )

                if clips is None:
                    continue

                for clip_idx, tensor in enumerate(clips):

                    save_data = {

                        "video_id":
                        os.path.splitext(video)[0],

                        "clip_index":
                        clip_idx,

                        "frames":
                        tensor
                    }

                    save_name = (
                        f"{os.path.splitext(video)[0]}"
                        f"_clip{clip_idx}.pt"
                    )

                    save_path = os.path.join(
                        out_dir,
                        save_name
                    )

                    torch.save(
                        save_data,
                        save_path
                    )

            except Exception as e:

                print(
                    f"\nFAILED: {video}"
                )

                print(e)

print("\nDataset caching complete.")